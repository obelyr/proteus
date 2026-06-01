"""E1 acceptance: compound runs in order; mid-chain failure returns to supervisor; resume works."""

from __future__ import annotations

from proteus.compound import (
    Approval,
    ApprovalKind,
    CompoundSequencer,
    CompoundStepSpec,
    Recovery,
    RecoveryKind,
    StepOutcome,
)
from proteus.service_handler import ServiceHandler
from proteus.trace import Outcome, read_traces


def _approve_all(msg, completed, step):
    return Approval(kind=ApprovalKind.APPROVE)


def _seq(tmp_path, *, approve=_approve_all, execute=None, on_failure=None):
    handler = ServiceHandler(trace_dir=tmp_path / "traces")

    def default_execute(step, accumulated, ctx):
        return StepOutcome(ok=True, output=f"{step.step_type}:done")

    def default_failure(step, error, attempts):
        return Recovery(kind=RecoveryKind.ABORT)

    seq = CompoundSequencer(
        handler,
        approve=approve,
        execute=execute or default_execute,
        on_failure=on_failure or default_failure,
    )
    return handler, seq


def _answer_build_use():
    return [
        CompoundStepSpec(step_type="direct_response", label="answer"),
        CompoundStepSpec(step_type="skill_build", label="build"),
        CompoundStepSpec(step_type="skill_usage", label="use"),
    ]


# -- ordered execution ----------------------------------------------------------------------------
def test_compound_runs_in_order(tmp_path):
    order = []

    def execute(step, accumulated, ctx):
        order.append(step.step_type)
        return StepOutcome(ok=True, output=f"{step.step_type}:ok")

    handler, seq = _seq(tmp_path, execute=execute)
    parent = handler.start_task("s1")
    result = seq.run(_answer_build_use(), "do the compound thing", parent, chain_id="c1")

    assert result.completed is True and result.aborted is False
    assert order == ["direct_response", "skill_build", "skill_usage"]
    assert result.step_outputs == ["direct_response:ok", "skill_build:ok", "skill_usage:ok"]


def test_later_step_sees_earlier_outputs(tmp_path):
    seen_accumulated = []

    def execute(step, accumulated, ctx):
        seen_accumulated.append(dict(accumulated))
        return StepOutcome(ok=True, output=f"{step.step_type}:ok")

    handler, seq = _seq(tmp_path, execute=execute)
    parent = handler.start_task("s1")
    seq.run(_answer_build_use(), "msg", parent, chain_id="c1")
    # the 3rd step's accumulated view contains the first two steps' outputs
    assert seen_accumulated[2] == {"0": "direct_response:ok", "1": "skill_build:ok"}


def test_step_traces_link_to_parent(tmp_path):
    handler, seq = _seq(tmp_path)
    parent = handler.start_task("s1")
    handler.finish_task(parent, Outcome.SUCCESS)
    seq.run(_answer_build_use(), "msg", parent, chain_id="c1")

    records = read_traces(tmp_path / "traces")
    children = [r for r in records if r.parent_task_id == parent.task_id]
    assert len(children) == 3  # one child trace per step


# -- approval hooks -------------------------------------------------------------------------------
def test_approval_abort_stops_chain(tmp_path):
    def approve(msg, completed, step):
        # abort right before the 2nd step
        return Approval(kind=ApprovalKind.ABORT) if step.step_type == "skill_build" else Approval(kind=ApprovalKind.APPROVE)

    handler, seq = _seq(tmp_path, approve=approve)
    parent = handler.start_task("s1")
    result = seq.run(_answer_build_use(), "msg", parent, chain_id="c1")
    assert result.aborted is True and result.completed is False
    assert result.step_outputs == ["direct_response:done"]


def test_approval_respec_replaces_step(tmp_path):
    def approve(msg, completed, step):
        if step.step_type == "skill_build":
            return Approval(kind=ApprovalKind.RESPEC, new_spec=CompoundStepSpec(step_type="replaced"))
        return Approval(kind=ApprovalKind.APPROVE)

    executed = []

    def execute(step, accumulated, ctx):
        executed.append(step.step_type)
        return StepOutcome(ok=True, output=f"{step.step_type}:ok")

    handler, seq = _seq(tmp_path, approve=approve, execute=execute)
    parent = handler.start_task("s1")
    seq.run(_answer_build_use(), "msg", parent, chain_id="c1")
    assert executed == ["direct_response", "replaced", "skill_usage"]


# -- failure → supervisor recovery ----------------------------------------------------------------
def test_failure_returns_to_supervisor_and_retries(tmp_path):
    attempts_by_step = {}

    def execute(step, accumulated, ctx):
        n = attempts_by_step.get(step.step_type, 0) + 1
        attempts_by_step[step.step_type] = n
        # the build step fails once, then succeeds on retry
        if step.step_type == "skill_build" and n == 1:
            return StepOutcome(ok=False, error="build failed")
        return StepOutcome(ok=True, output=f"{step.step_type}:ok")

    failure_calls = []

    def on_failure(step, error, attempts):
        failure_calls.append((step.step_type, error, attempts))
        return Recovery(kind=RecoveryKind.RETRY)

    handler, seq = _seq(tmp_path, execute=execute, on_failure=on_failure)
    parent = handler.start_task("s1")
    result = seq.run(_answer_build_use(), "msg", parent, chain_id="c1")
    assert result.completed is True
    assert failure_calls == [("skill_build", "build failed", 1)]
    assert attempts_by_step["skill_build"] == 2  # failed once, retried, succeeded


def test_failure_fallback_substitutes_output(tmp_path):
    def execute(step, accumulated, ctx):
        if step.step_type == "skill_build":
            return StepOutcome(ok=False, error="nope")
        return StepOutcome(ok=True, output=f"{step.step_type}:ok")

    def on_failure(step, error, attempts):
        return Recovery(kind=RecoveryKind.FALLBACK, fallback_output="FELL_BACK")

    handler, seq = _seq(tmp_path, execute=execute, on_failure=on_failure)
    parent = handler.start_task("s1")
    result = seq.run(_answer_build_use(), "msg", parent, chain_id="c1")
    assert result.completed is True
    assert result.step_outputs == ["direct_response:ok", "FELL_BACK", "skill_usage:ok"]


def test_failure_abort_stops_chain(tmp_path):
    def execute(step, accumulated, ctx):
        if step.step_type == "skill_build":
            return StepOutcome(ok=False, error="fatal")
        return StepOutcome(ok=True, output="ok")

    def on_failure(step, error, attempts):
        return Recovery(kind=RecoveryKind.ABORT)

    handler, seq = _seq(tmp_path, execute=execute, on_failure=on_failure)
    parent = handler.start_task("s1")
    result = seq.run(_answer_build_use(), "msg", parent, chain_id="c1")
    assert result.aborted is True


# -- pause / resume -------------------------------------------------------------------------------
def test_midchain_clarification_pauses_and_resumes(tmp_path):
    def execute(step, accumulated, ctx):
        # the build step needs clarification until a clarification answer is present in the accumulation
        if step.step_type == "skill_build" and "clarification" not in accumulated:
            return StepOutcome(ok=False, needs_clarification=True, questions=["which format?"])
        return StepOutcome(ok=True, output=f"{step.step_type}:ok")

    handler, seq = _seq(tmp_path, execute=execute)
    parent = handler.start_task("s1")
    result = seq.run(_answer_build_use(), "msg", parent, chain_id="c1")

    # paused at the build step with a resume token
    assert result.completed is False
    assert result.resume_token is not None
    assert result.resume_token.questions == ["which format?"]
    assert result.resume_token.paused_at_index == 1

    # resume with an answer → chain continues to completion
    resumed = seq.resume(result.resume_token, "json format")
    assert resumed.completed is True
    # the build + use steps now appear in the final outputs
    assert any("skill_usage:ok" in o for o in resumed.step_outputs)
