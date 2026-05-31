"""B7 acceptance: trace exporter invariants — tagging, schema, idempotent replay, parent links."""

from __future__ import annotations

import pytest

from proteus.trace import (
    TRACE_SCHEMA_VERSION,
    DecisionKind,
    Outcome,
    Reward,
    RewardComponents,
    TraceCollector,
    read_traces,
)


def test_refuses_untagged_trace():
    with pytest.raises(ValueError):
        TraceCollector(task_id="t1", harness_version="")


def test_collect_and_write(tmp_path):
    c = TraceCollector(task_id="t1", harness_version="sha256:abc", session_id="s1")
    c.set_input(text="hello", request_type="question")
    c.add_decision(DecisionKind.ROUTER, {"request_type": "question"})
    c.add_decision(DecisionKind.SUPERVISOR, {"solution_type": "direct_response"})
    c.add_action("http_get", {"url": "x"})
    c.add_observation("got 200")
    c.set_outcome(Outcome.SUCCESS, "the answer")
    c.set_reward(Reward(scalar=0.9, components=RewardComponents(outcome=1.0)))
    c.write(tmp_path)

    recs = read_traces(tmp_path)
    assert len(recs) == 1
    r = recs[0]
    assert r.task_id == "t1" and r.harness_version == "sha256:abc"
    assert r.trace_schema_version == TRACE_SCHEMA_VERSION
    assert [d.kind for d in r.decisions] == [DecisionKind.ROUTER, DecisionKind.SUPERVISOR]
    assert r.outcome == Outcome.SUCCESS
    assert r.reward and r.reward.scalar == 0.9


def test_idempotent_last_wins(tmp_path):
    """Re-finishing the same task_id yields a single record (last-wins view of append-only log)."""
    c1 = TraceCollector(task_id="t1", harness_version="v1")
    c1.set_outcome(Outcome.FAILED)
    c1.write(tmp_path)

    c2 = TraceCollector(task_id="t1", harness_version="v1")
    c2.set_outcome(Outcome.SUCCESS)
    c2.write(tmp_path)

    recs = read_traces(tmp_path)
    assert len(recs) == 1
    assert recs[0].outcome == Outcome.SUCCESS


def test_parent_task_links(tmp_path):
    parent = TraceCollector(task_id="p", harness_version="v1")
    parent.write(tmp_path)
    child = TraceCollector(task_id="c", harness_version="v1", parent_task_id="p")
    child.write(tmp_path)

    recs = {r.task_id: r for r in read_traces(tmp_path)}
    assert recs["c"].parent_task_id == "p"
    assert recs["p"].parent_task_id is None


def test_callback_ingests_events(tmp_path):
    """A fake OpenHands ActionEvent/ObservationEvent flows through the callback into the record."""

    class FakeAction:
        kind = "http_get"

    class ActionEvent:
        action = FakeAction()

    class ObservationEvent:
        observation = "result text"

    c = TraceCollector(task_id="t1", harness_version="v1")
    cb = c.callback()
    cb(ActionEvent())
    cb(ObservationEvent())
    c.write(tmp_path)

    r = read_traces(tmp_path)[0]
    assert any(a.name == "http_get" for a in r.actions)
    assert any("result text" in o.summary for o in r.observations)


def test_ingest_never_raises(tmp_path):
    c = TraceCollector(task_id="t1", harness_version="v1")
    c.ingest_event(object())  # unknown event → ignored, no raise
    c.write(tmp_path)
    assert read_traces(tmp_path)[0].task_id == "t1"
