"""ProteusApp — top-level composition + the end-to-end turn orchestrator.

This is the wiring layer (not PROTECTED core): it composes the PROTECTED service handler with the router,
supervisor, context manager, LLM adapter, and trace seam into one ``handle()`` call. The flow is the
agent-lane Proteus spine:

    user message → router → supervisor → solution dispatch (via the bus) → response, traced throughout.

Solutions are dispatched as typed signals through the ServiceHandler bus (routing by signal type), so the
trace records every Proteus-level decision (the seam gap) and the run is tagged with harness_version.
The UI-facing ``handle_stream()`` method adds a fast deterministic conversation lane ahead of that spine
for normal chat turns.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from proteus.config import role_configs
from proteus.conversation import ConversationResponder
from proteus.context import (
    TaskState,
    TaskStateMachine,
    assemble_payload,
    input_digest,
)
from proteus.intent import IntentDecision, IntentGate
from proteus.llm import LLMAdapter
from proteus.router import Router
from proteus.service_handler import ServiceHandler, TaskContext
from proteus.signals import (
    ClarificationRequest,
    DirectResponse,
    SignalType,
    SupervisorResponse,
)
from proteus.skills import SkillExecutor, SkillsLibrary, SkillUsageSpec
from proteus.supervisor import Supervisor
from proteus.trace import DEFAULT_TRACE_DIR, Outcome


@dataclass
class TurnResult:
    """What one handled turn returns to the UI."""

    text: str
    solution_type: str
    task_id: str
    harness_version: str
    lane: str = "agent"


@dataclass
class TurnStatus:
    """A lightweight progress event for one handled turn."""

    stage: str
    task_id: str
    elapsed_s: float


@dataclass
class TurnToken:
    """One streamed assistant text chunk for a handled turn."""

    text: str
    task_id: str
    elapsed_s: float


StatusCallback = Callable[[TurnStatus], None]
TokenCallback = Callable[[TurnToken], None]


class ProteusApp:
    def __init__(
        self,
        *,
        adapter: LLMAdapter | None = None,
        router: Router | None = None,
        supervisor: Supervisor | None = None,
        intent_gate: IntentGate | None = None,
        conversation_responder: ConversationResponder | None = None,
        skills: SkillsLibrary | None = None,
        skill_executor: SkillExecutor | None = None,
        skill_search_k: int = 3,
        trace_dir: Path | str = DEFAULT_TRACE_DIR,
    ) -> None:
        self.adapter = adapter or LLMAdapter(role_configs())
        self.router = router or Router(self.adapter)
        self.supervisor = supervisor or Supervisor(self.adapter)
        self.intent_gate = intent_gate or IntentGate()
        self.conversation_responder = conversation_responder or ConversationResponder(self.adapter)
        # Skills library is optional — when absent, the harness simply never proposes skill_usage (D3).
        self.skills = skills
        self.skill_executor = skill_executor or (SkillExecutor(self.adapter) if skills else None)
        self.skill_search_k = skill_search_k
        self.handler = ServiceHandler(trace_dir=trace_dir)
        self._register_solution_handlers()

    # -- solution handlers (registered on the bus; routing by signal type) ----------------------------
    def _register_solution_handlers(self) -> None:
        def on_direct_response(sig: DirectResponse, ctx: TaskContext) -> str:
            ctx.session.add_turn("assistant", sig.text)
            return sig.text

        def on_clarification(sig: ClarificationRequest, ctx: TaskContext) -> str:
            text = "I need a bit more to go on:\n" + "\n".join(f"  • {q}" for q in sig.questions)
            ctx.session.add_turn("assistant", text)
            return text

        self.handler.register_handler(SignalType.DIRECT_RESPONSE, on_direct_response)
        self.handler.register_handler(SignalType.CLARIFICATION_REQUEST, on_clarification)

    # -- skill usage (D3) -----------------------------------------------------------------------------
    def _search_skills(self, text: str) -> list[str]:
        """Names of skills whose descriptions match ``text`` (empty if no library is configured)."""
        if self.skills is None:
            return []
        try:
            return [s.name for s in self.skills.search(text, k=self.skill_search_k)]
        except Exception:  # noqa: BLE001 - retrieval must never crash a turn; just offer no matches
            return []

    def _run_skill_usage(self, resp: SupervisorResponse, text: str, ctx: TaskContext) -> str:
        """Load the chosen skill, execute it against the message, record usage, return the response text.

        Skill output is delivered through the normal ``DirectResponse`` handler so it is traced and added
        to session history like any other answer; the turn's ``solution_type``/tier already mark it as a
        skill usage. Falls back to a direct apology if the library/skill is unexpectedly unavailable.
        """
        spec = SkillUsageSpec(skill_name=resp.spec.get("skill_name", ""))
        if self.skills is None or self.skill_executor is None or not spec.skill_name:
            return self.handler.dispatch(
                DirectResponse(text="I couldn't run that skill."), ctx
            )

        loaded = self.skills.get(spec.skill_name)
        if loaded is None:
            return self.handler.dispatch(
                DirectResponse(text=f"Skill {spec.skill_name!r} is no longer available."), ctx
            )

        result = self.skill_executor.execute(loaded, text, spec)
        # Recording usage must not sink an otherwise-successful turn — the skill can vanish from disk
        # between execution and bookkeeping (record_usage re-loads it and would KeyError).
        try:
            self.skills.record_usage(spec.skill_name, success=result.ok)
        except KeyError:
            pass
        ctx.record_supervisor({"skill_name": spec.skill_name, "skill_ok": result.ok})
        return self.handler.dispatch(DirectResponse(text=result.text), ctx)

    # -- the turn orchestrator ------------------------------------------------------------------------
    def handle(
        self,
        text: str,
        *,
        session_id: str = "default",
        on_status: StatusCallback | None = None,
    ) -> TurnResult:
        ctx = self.handler.start_task(session_id)
        ctx.session.add_turn("user", text)
        sm = TaskStateMachine()
        turn_start = time.perf_counter()

        def emit(stage: str) -> None:
            if on_status is not None:
                on_status(
                    TurnStatus(
                        stage=stage,
                        task_id=ctx.task_id,
                        elapsed_s=time.perf_counter() - turn_start,
                    )
                )

        try:
            # 1) route
            sm.to(TaskState.ROUTING)
            emit("routing")
            router_start = time.perf_counter()
            router_resp = self.router.route(text, session_id=session_id)
            router_latency_s = time.perf_counter() - router_start
            router_detail = router_resp.model_dump(mode="json", exclude_none=True)
            router_detail["latency_s"] = router_latency_s
            ctx.record_router(router_detail)
            ctx.collector.set_input(**input_digest(text, router_resp))

            # 2) supervise
            sm.to(TaskState.SUPERVISING)
            emit("supervising")
            skill_matches = self._search_skills(text)
            payload = assemble_payload(
                text,
                router_resp,
                ctx.session,
                harness_version=ctx.collector.record.harness_version,
                skill_matches=skill_matches,
            )
            supervisor_start = time.perf_counter()
            supervisor_resp: SupervisorResponse = self.supervisor.decide(payload)
            supervisor_latency_s = time.perf_counter() - supervisor_start
            ctx.record_supervisor(
                {
                    "solution_type": supervisor_resp.solution_type,
                    "latency_s": supervisor_latency_s,
                }
            )
            ctx.record_resolution_tier(_tier_for(supervisor_resp.solution_type))

            # 3) respond — dispatch the solution as a signal through the bus
            sm.to(TaskState.RESPONDING)
            emit("responding")
            if supervisor_resp.solution_type == "skill_usage":
                response_text = self._run_skill_usage(supervisor_resp, text, ctx)
            else:
                out_signal = _solution_signal(supervisor_resp)
                result = self.handler.dispatch(out_signal, ctx)
                response_text = result if isinstance(result, str) else str(result)

            self.handler.finish_task(ctx, Outcome.SUCCESS, response_digest=response_text)
            sm.to(TaskState.DONE)
            return TurnResult(
                text=response_text,
                solution_type=supervisor_resp.solution_type,
                task_id=ctx.task_id,
                harness_version=ctx.collector.record.harness_version,
                lane="agent",
            )
        except Exception as e:  # noqa: BLE001 - top-level guard: never crash the bus on a turn
            ctx.collector.add_error("app.handle", repr(e))
            self.handler.finish_task(ctx, Outcome.FAILED, response_digest=repr(e))
            return TurnResult(
                text=f"(internal error: {e})",
                solution_type="error",
                task_id=ctx.task_id,
                harness_version=ctx.collector.record.harness_version,
                lane="agent",
            )

    def handle_stream(
        self,
        text: str,
        *,
        session_id: str = "default",
        on_status: StatusCallback | None = None,
        on_token: TokenCallback | None = None,
    ) -> TurnResult:
        """UI-facing turn handler with a fast conversation lane and full agent escalation.

        Normal chat/question turns avoid the expensive router/supervisor control plane. Action-oriented
        turns still use ``handle()``, preserving the pure harness flow where it matters.
        """
        gate_start = time.perf_counter()
        decision = self.intent_gate.classify(text)
        gate_latency_s = time.perf_counter() - gate_start
        if decision.mode == "agent":
            return self.handle(text, session_id=session_id, on_status=on_status)
        return self._handle_conversation(
            text,
            session_id=session_id,
            decision=decision,
            gate_latency_s=gate_latency_s,
            on_status=on_status,
            on_token=on_token,
        )

    def _handle_conversation(
        self,
        text: str,
        *,
        session_id: str,
        decision: IntentDecision,
        gate_latency_s: float,
        on_status: StatusCallback | None,
        on_token: TokenCallback | None,
    ) -> TurnResult:
        ctx = self.handler.start_task(session_id)
        prior_history = list(ctx.session.history)
        ctx.session.add_turn("user", text)
        sm = TaskStateMachine()
        turn_start = time.perf_counter()

        def emit_status(stage: str) -> None:
            if on_status is not None:
                on_status(
                    TurnStatus(
                        stage=stage,
                        task_id=ctx.task_id,
                        elapsed_s=time.perf_counter() - turn_start,
                    )
                )

        def emit_token(chunk: str) -> None:
            if on_token is not None and chunk:
                on_token(
                    TurnToken(
                        text=chunk,
                        task_id=ctx.task_id,
                        elapsed_s=time.perf_counter() - turn_start,
                    )
                )

        try:
            sm.to(TaskState.ROUTING)
            emit_status("routing")
            ctx.collector.set_input(
                message=text[:300],
                request_type=decision.request_type,
                confidence=decision.confidence,
                intent_mode=decision.mode,
            )
            ctx.record_router(
                {
                    "source": "intent_gate",
                    "lane": "conversation",
                    "request_type": decision.request_type,
                    "confidence": decision.confidence,
                    "reason": decision.reason,
                    "latency_s": gate_latency_s,
                }
            )
            ctx.record_resolution_tier("conversation")

            sm.to(TaskState.RESPONDING)
            emit_status("responding")
            chunks: list[str] = []
            for chunk in self.conversation_responder.stream(text, prior_history):
                chunks.append(chunk)
                emit_token(chunk)
            response_text = "".join(chunks).strip() or "I'm here."
            ctx.session.add_turn("assistant", response_text)

            self.handler.finish_task(ctx, Outcome.SUCCESS, response_digest=response_text)
            sm.to(TaskState.DONE)
            return TurnResult(
                text=response_text,
                solution_type="conversation",
                task_id=ctx.task_id,
                harness_version=ctx.collector.record.harness_version,
                lane="conversation",
            )
        except Exception as e:  # noqa: BLE001 - top-level guard: never crash the UI lane
            ctx.collector.add_error("app.handle_stream", repr(e))
            self.handler.finish_task(ctx, Outcome.FAILED, response_digest=repr(e))
            return TurnResult(
                text=f"(internal error: {e})",
                solution_type="error",
                task_id=ctx.task_id,
                harness_version=ctx.collector.record.harness_version,
                lane="conversation",
            )


def _solution_signal(resp: SupervisorResponse):
    if resp.solution_type == "direct_response":
        return DirectResponse(text=resp.spec.get("response", ""))
    if resp.solution_type == "clarification_request":
        return ClarificationRequest(questions=resp.spec.get("questions", []))
    raise NotImplementedError(f"solution_type {resp.solution_type!r} not wired in the app yet")


def _tier_for(solution_type: str) -> str:
    # Resolution tier for the reward/efficiency signal (richer at Milestone D8).
    return {
        "direct_response": "direct",
        "clarification_request": "clarification",
        "skill_usage": "skill",
        "skill_build": "build",
        "computer_use": "cua",
    }.get(solution_type, "unknown")
