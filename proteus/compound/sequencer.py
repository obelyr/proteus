"""Compound sequencing — run an ordered multi-step solution with per-step supervisor control.

Some requests need several solutions in sequence (e.g. *answer a question → build a skill → use it*). The
``CompoundSequencer`` executes such an ordered list with the supervisor kept in the loop:

  - **Before each step** it calls an ``approve`` hook (the supervisor, re-prompted with the original message
    + completed steps/outputs + the next step's spec) which may **approve**, **re-spec** (replace the step),
    or **abort** the chain.
  - It executes the step via an injected ``execute`` hook, accumulating each result in a **compound-scoped**
    slot (the D5 ``BuildAccumulator``) so later steps and the final synthesis can see earlier outputs.
  - A step may request **clarification** mid-chain — the sequencer **pauses** and returns a ``ResumeToken``
    capturing where it stopped; ``resume(token, answer)`` continues from there.
  - A step **failure** hands control back to a ``on_failure`` policy hook (the supervisor) which may
    **retry**, **replace** the step, **fallback**, or **abort**.
  - Each step runs under its own child ``TaskContext`` (``start_task(parent_task_id=...)``) so step traces
    link to the parent chain (the optimizer sees the whole tree).

All hooks are injectable callables (modularity rule) so the chain is testable without live models. This is
wiring (not PROTECTED): the supervisor *decisions* it surfaces are recorded into the trace seam as usual.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from proteus.memory import BuildAccumulator
from proteus.service_handler import ServiceHandler, TaskContext
from proteus.trace import Outcome


class CompoundStepSpec(BaseModel):
    """One step in an ordered compound solution."""

    model_config = ConfigDict(extra="forbid")
    step_type: str  # e.g. direct_response | skill_build | skill_usage
    spec: dict = Field(default_factory=dict)
    label: str = ""


class StepOutcome(BaseModel):
    """Result of executing one step."""

    model_config = ConfigDict(extra="forbid")
    ok: bool
    output: str = ""
    error: str | None = None
    needs_clarification: bool = False
    questions: list[str] = Field(default_factory=list)


class ApprovalKind(str, Enum):
    APPROVE = "approve"
    RESPEC = "respec"
    ABORT = "abort"


class Approval(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: ApprovalKind
    new_spec: CompoundStepSpec | None = None
    reason: str = ""


class RecoveryKind(str, Enum):
    RETRY = "retry"
    REPLACE = "replace"
    FALLBACK = "fallback"
    ABORT = "abort"


class Recovery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: RecoveryKind
    new_spec: CompoundStepSpec | None = None
    fallback_output: str = ""
    reason: str = ""


class ResumeToken(BaseModel):
    """Captures a paused chain so it can be resumed after a mid-chain clarification."""

    model_config = ConfigDict(extra="forbid")
    chain_id: str
    paused_at_index: int
    questions: list[str] = Field(default_factory=list)


class CompoundResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chain_id: str
    completed: bool
    aborted: bool = False
    step_outputs: list[str] = Field(default_factory=list)
    resume_token: ResumeToken | None = None
    detail: str = ""


# Hook signatures (all injectable).
ApproveHook = Callable[[str, list[str], CompoundStepSpec], Approval]
ExecuteHook = Callable[[CompoundStepSpec, dict, TaskContext], StepOutcome]
FailureHook = Callable[[CompoundStepSpec, str, int], Recovery]

MAX_STEP_RETRIES = 3


class CompoundSequencer:
    """Runs an ordered compound solution with per-step supervisor approval, accumulation, and recovery."""

    def __init__(
        self,
        handler: ServiceHandler,
        *,
        approve: ApproveHook,
        execute: ExecuteHook,
        on_failure: FailureHook,
        accumulator: BuildAccumulator | None = None,
        max_step_retries: int = MAX_STEP_RETRIES,
    ) -> None:
        self._handler = handler
        self._approve = approve
        self._execute = execute
        self._on_failure = on_failure
        self._acc = accumulator or BuildAccumulator()
        self._max_step_retries = max_step_retries
        # In-flight chains, kept so a paused chain can be resumed.
        self._chains: dict[str, _ChainState] = {}

    def run(
        self,
        steps: list[CompoundStepSpec],
        original_message: str,
        parent_ctx: TaskContext,
        *,
        chain_id: str,
    ) -> CompoundResult:
        """Execute the ordered steps from the start. Returns completed / aborted / paused (resume token)."""
        if not steps:
            return CompoundResult(chain_id=chain_id, completed=True, detail="empty chain")
        state = _ChainState(
            chain_id=chain_id,
            steps=list(steps),
            original_message=original_message,
            parent_ctx=parent_ctx,
        )
        self._chains[chain_id] = state
        return self._drive(state, start_index=0)

    def resume(self, token: ResumeToken, answer: str) -> CompoundResult:
        """Continue a paused chain after a mid-chain clarification was answered."""
        state = self._chains.get(token.chain_id)
        if state is None:
            raise KeyError(f"no paused chain {token.chain_id!r} to resume")
        # The clarification answer becomes additional context the resumed step can see — recorded in the
        # compound-scoped accumulation (so the executor's ``accumulated`` view includes it).
        state.results["clarification"] = answer
        return self._drive(state, start_index=token.paused_at_index)

    def _drive(self, state: _ChainState, *, start_index: int) -> CompoundResult:
        index = start_index
        while index < len(state.steps):
            step = state.steps[index]

            # 1) supervisor approval before the step
            approval = self._approve(state.original_message, list(state.outputs), step)
            if approval.kind is ApprovalKind.ABORT:
                return self._finish(state, completed=False, aborted=True, detail=f"aborted before step {index}: {approval.reason}")
            if approval.kind is ApprovalKind.RESPEC and approval.new_spec is not None:
                step = approval.new_spec
                state.steps[index] = step

            # 2) execute with failure recovery
            outcome, aborted, fallback = self._execute_with_recovery(state, step, index)
            if aborted:
                return self._finish(state, completed=False, aborted=True, detail=f"aborted at step {index}")

            # 3) mid-chain clarification → pause with a resume token
            if outcome is not None and outcome.needs_clarification:
                token = ResumeToken(chain_id=state.chain_id, paused_at_index=index, questions=outcome.questions)
                return CompoundResult(
                    chain_id=state.chain_id,
                    completed=False,
                    step_outputs=list(state.outputs),
                    resume_token=token,
                    detail="paused for clarification",
                )

            output = fallback if outcome is None else outcome.output
            state.outputs.append(output)
            self._acc_record(state, index, output)
            index += 1

        return self._finish(state, completed=True)

    def _execute_with_recovery(
        self,
        state: _ChainState,
        step: CompoundStepSpec,
        index: int,
    ) -> tuple[StepOutcome | None, bool, str]:
        """Run one step, applying the failure policy on error. Returns (outcome|None, aborted, fallback)."""
        attempts = 0
        current = step
        while True:
            attempts += 1
            child = self._handler.start_task(
                state.parent_ctx.session.session_id, parent_task_id=state.parent_ctx.task_id
            )
            child.collector.set_input(chain_id=state.chain_id, step_index=index, step_type=current.step_type)
            child.record_resolution_tier("compound_step")
            try:
                outcome = self._execute(current, dict(self._acc_view(state)), child)
            except Exception as e:  # noqa: BLE001 - turn an exception into the failure-policy path
                outcome = StepOutcome(ok=False, error=repr(e))

            if outcome.ok or outcome.needs_clarification:
                self._handler.finish_task(child, Outcome.SUCCESS, response_digest=outcome.output[:200])
                return outcome, False, ""

            # failed → finish this attempt's trace, then ask the policy what to do
            self._handler.finish_task(child, Outcome.FAILED, response_digest=outcome.error or "step failed")
            recovery = self._on_failure(current, outcome.error or "step failed", attempts)
            if recovery.kind is RecoveryKind.ABORT or attempts > self._max_step_retries:
                return None, True, ""
            if recovery.kind is RecoveryKind.FALLBACK:
                return None, False, recovery.fallback_output
            if recovery.kind is RecoveryKind.REPLACE and recovery.new_spec is not None:
                current = recovery.new_spec
                state.steps[index] = current
            # RETRY (or REPLACE) → loop again

    # -- accumulation (compound-scoped) -----------------------------------------------------------
    def _acc_key(self, chain_id: str) -> str:
        return f"compound:{chain_id}"

    def _acc_record(self, state: _ChainState, index: int, output: str) -> None:
        state.results[str(index)] = output

    def _acc_view(self, state: _ChainState) -> dict:
        return dict(state.results)

    def _finish(self, state: _ChainState, *, completed: bool, aborted: bool = False, detail: str = "") -> CompoundResult:
        self._chains.pop(state.chain_id, None)
        return CompoundResult(
            chain_id=state.chain_id,
            completed=completed,
            aborted=aborted,
            step_outputs=list(state.outputs),
            detail=detail,
        )


class _ChainState:
    """Mutable in-flight state for one compound chain (kept so it can be paused/resumed)."""

    def __init__(
        self,
        *,
        chain_id: str,
        steps: list[CompoundStepSpec],
        original_message: str,
        parent_ctx: TaskContext,
    ) -> None:
        self.chain_id = chain_id
        self.steps = steps
        self.original_message = original_message
        self.parent_ctx = parent_ctx
        self.outputs: list[str] = []
        self.results: dict[str, str] = {}
