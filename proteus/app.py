"""ProteusApp — top-level composition + the end-to-end turn orchestrator.

This is the wiring layer (not PROTECTED core): it composes the PROTECTED service handler with the router,
supervisor, context manager, LLM adapter, and trace seam into one ``handle()`` call. The flow is the
Proteus spine:

    user message → router → supervisor → solution dispatch (via the bus) → response, traced throughout.

Solutions are dispatched as typed signals through the ServiceHandler bus (routing by signal type), so the
trace records every Proteus-level decision (the seam gap) and the run is tagged with harness_version.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from proteus.context import (
    TaskState,
    TaskStateMachine,
    assemble_payload,
    input_digest,
)
from proteus.llm import LLMAdapter
from proteus.router import Router
from proteus.service_handler import ServiceHandler, TaskContext
from proteus.signals import (
    ClarificationRequest,
    DirectResponse,
    SignalType,
    SupervisorResponse,
)
from proteus.supervisor import Supervisor
from proteus.trace import DEFAULT_TRACE_DIR, Outcome


@dataclass
class TurnResult:
    """What one handled turn returns to the UI."""

    text: str
    solution_type: str
    task_id: str
    harness_version: str


class ProteusApp:
    def __init__(
        self,
        *,
        adapter: LLMAdapter | None = None,
        router: Router | None = None,
        supervisor: Supervisor | None = None,
        trace_dir: Path | str = DEFAULT_TRACE_DIR,
    ) -> None:
        self.adapter = adapter or LLMAdapter()
        self.router = router or Router(self.adapter)
        self.supervisor = supervisor or Supervisor(self.adapter)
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

    # -- the turn orchestrator ------------------------------------------------------------------------
    def handle(self, text: str, *, session_id: str = "default") -> TurnResult:
        ctx = self.handler.start_task(session_id)
        ctx.session.add_turn("user", text)
        sm = TaskStateMachine()

        try:
            # 1) route
            sm.to(TaskState.ROUTING)
            router_resp = self.router.route(text, session_id=session_id)
            ctx.record_router(router_resp.model_dump(mode="json", exclude_none=True))
            ctx.collector.set_input(**input_digest(text, router_resp))

            # 2) supervise
            sm.to(TaskState.SUPERVISING)
            payload = assemble_payload(
                text,
                router_resp,
                ctx.session,
                harness_version=ctx.collector.record.harness_version,
            )
            supervisor_resp: SupervisorResponse = self.supervisor.decide(payload)
            ctx.record_supervisor({"solution_type": supervisor_resp.solution_type})
            ctx.record_resolution_tier(_tier_for(supervisor_resp.solution_type))

            # 3) respond — dispatch the solution as a signal through the bus
            sm.to(TaskState.RESPONDING)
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
            )
        except Exception as e:  # noqa: BLE001 - top-level guard: never crash the bus on a turn
            ctx.collector.add_error("app.handle", repr(e))
            self.handler.finish_task(ctx, Outcome.FAILED, response_digest=repr(e))
            return TurnResult(
                text=f"(internal error: {e})",
                solution_type="error",
                task_id=ctx.task_id,
                harness_version=ctx.collector.record.harness_version,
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
