"""F1 acceptance: varied runs → meta-harness-ingestible traces (schema-checked); all invariants pass.

This re-checks the seam (B7) against everything the milestone-D/E paths now record: ordered
(decision, action, observation), resolution tier, outcome, reward, parent links — and confirms a varied
run produces a complete, replayable, schema-valid TraceRecord the outer loop (F) can consume.
"""

from __future__ import annotations

from proteus.service_handler import ServiceHandler
from proteus.trace import Outcome, read_traces
from proteus.trace.record import (
    TRACE_SCHEMA_VERSION,
    DecisionKind,
    Reward,
    RewardComponents,
    TraceRecord,
)


def _varied_task(handler: ServiceHandler, session="s1"):
    """A task exercising every recorded field: decisions, action/observation, reward, timing."""
    ctx = handler.start_task(session)
    ctx.session.add_turn("user", "do a varied thing")
    ctx.collector.set_input(message="do a varied thing", request_type="build")
    ctx.record_router({"request_type": "build", "confidence": 0.9})
    ctx.record_supervisor({"solution_type": "skill_build"})
    ctx.record_resolution_tier("build")
    ctx.collector.add_action("tool.http_get", {"url": "x"})
    ctx.collector.add_observation("got 200 OK")
    ctx.collector.set_reward(
        Reward(scalar=0.75, components=RewardComponents(verification=0.75, outcome=1.0))
    )
    handler.finish_task(ctx, Outcome.SUCCESS, response_digest="done")
    return ctx


# -- completeness ---------------------------------------------------------------------------------
def test_varied_run_records_every_required_field(tmp_path):
    handler = ServiceHandler(trace_dir=tmp_path / "traces")
    ctx = _varied_task(handler)

    rec = next(r for r in read_traces(tmp_path / "traces") if r.task_id == ctx.task_id)
    # F1 requirement: every run records harness_version, ordered (decision/action/observation),
    # resolution tier, outcome, and reward.
    assert rec.harness_version
    assert rec.trace_schema_version == TRACE_SCHEMA_VERSION
    kinds = [d.kind for d in rec.decisions]
    assert DecisionKind.ROUTER in kinds
    assert DecisionKind.SUPERVISOR in kinds
    assert DecisionKind.RESOLUTION_TIER in kinds
    assert any(d.detail.get("tier") == "build" for d in rec.decisions)
    assert rec.actions and rec.actions[0].name == "tool.http_get"
    assert rec.observations and "200" in rec.observations[0].summary
    assert rec.outcome == Outcome.SUCCESS
    assert rec.reward is not None and rec.reward.scalar == 0.75
    # resolution tier is mirrored onto Timing as a first-class efficiency field (F1 completeness)
    assert rec.timing.resolution_tier == "build"


def test_decisions_actions_observations_are_step_ordered(tmp_path):
    handler = ServiceHandler(trace_dir=tmp_path / "traces")
    ctx = _varied_task(handler)
    rec = next(r for r in read_traces(tmp_path / "traces") if r.task_id == ctx.task_id)
    # steps are monotonically non-decreasing within each ordered list (a global step counter)
    for seq in (rec.decisions, rec.actions, rec.observations):
        steps = [item.step for item in seq]
        assert steps == sorted(steps)


# -- invariants -----------------------------------------------------------------------------------
def test_idempotent_replay_yields_identical_record(tmp_path):
    handler = ServiceHandler(trace_dir=tmp_path / "traces")
    ctx = _varied_task(handler)
    first = next(r for r in read_traces(tmp_path / "traces") if r.task_id == ctx.task_id)

    # re-write the same collector → last-wins, identical record (idempotent seam invariant)
    handler.finish_task(ctx, Outcome.SUCCESS, response_digest="done")
    records = [r for r in read_traces(tmp_path / "traces") if r.task_id == ctx.task_id]
    assert len(records) == 1
    assert records[0].model_dump() == first.model_dump()


def test_trace_is_schema_valid_json_roundtrip(tmp_path):
    handler = ServiceHandler(trace_dir=tmp_path / "traces")
    ctx = _varied_task(handler)
    rec = next(r for r in read_traces(tmp_path / "traces") if r.task_id == ctx.task_id)
    # the record round-trips through its own schema (meta-harness ingests it as JSONL)
    blob = rec.model_dump_json()
    restored = TraceRecord.model_validate_json(blob)
    assert restored.model_dump() == rec.model_dump()


def test_subagent_tree_reconstructs_via_parent_task_id(tmp_path):
    handler = ServiceHandler(trace_dir=tmp_path / "traces")
    parent = handler.start_task("s1")
    handler.finish_task(parent, Outcome.SUCCESS)
    for i in range(3):
        child = handler.start_task("s1", parent_task_id=parent.task_id)
        child.record_resolution_tier("subagent")
        handler.finish_task(child, Outcome.SUCCESS)

    records = read_traces(tmp_path / "traces")
    children = [r for r in records if r.parent_task_id == parent.task_id]
    assert len(children) == 3
    # the whole tree is reconstructable: every child points at the parent, parent points at nothing
    parent_rec = next(r for r in records if r.task_id == parent.task_id)
    assert parent_rec.parent_task_id is None


def test_reward_only_references_recorded_fields(tmp_path):
    """Reward components must be derivable from recorded events (no kit fields) — seam invariant."""
    allowed = set(RewardComponents.model_fields)
    assert allowed == {"verification", "outcome", "skill_efficacy", "efficiency", "feedback"}
