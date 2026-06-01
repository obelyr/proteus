"""D5 acceptance: fan-out of N sub-tasks → N results → exactly one 'all complete'."""

from __future__ import annotations

import pytest

from proteus.memory import BuildAccumulator, ScratchStore
from proteus.service_handler import ServiceHandler
from proteus.subagents import SubAgentPool, SubAgentSpec


def test_fires_exactly_once_when_all_results_in():
    acc = BuildAccumulator()
    acc.register_build("b1", ["a", "b", "c"])
    fires: list[dict] = []

    def on_complete(results):
        fires.append(results)

    assert acc.record("b1", "a", {"v": 1}, on_complete=on_complete) is False
    assert acc.record("b1", "b", {"v": 2}, on_complete=on_complete) is False
    assert acc.is_complete("b1") is False
    assert acc.pending("b1") == {"c"}
    # the final result completes the build -> fires exactly once
    assert acc.record("b1", "c", {"v": 3}, on_complete=on_complete) is True
    assert len(fires) == 1
    assert set(fires[0]) == {"a", "b", "c"}


def test_no_double_fire_on_extra_or_repeat_results():
    acc = BuildAccumulator()
    acc.register_build("b1", ["a", "b"])
    fires: list[dict] = []
    acc.record("b1", "a", 1, on_complete=lambda r: fires.append(r))
    assert acc.record("b1", "b", 2, on_complete=lambda r: fires.append(r)) is True
    # a repeat of an already-recorded id must NOT fire again
    assert acc.record("b1", "b", 99, on_complete=lambda r: fires.append(r)) is False
    # an unexpected id is ignored entirely
    assert acc.record("b1", "z", 0, on_complete=lambda r: fires.append(r)) is False
    assert len(fires) == 1


def test_unknown_build_raises():
    acc = BuildAccumulator()
    with pytest.raises(KeyError):
        acc.record("nope", "a", 1)


def test_empty_expected_rejected():
    with pytest.raises(ValueError):
        BuildAccumulator().register_build("b", [])


def test_failure_results_still_complete_the_build():
    acc = BuildAccumulator()
    acc.register_build("b1", ["a", "b"])
    fired = []
    acc.record("b1", "a", {"ok": True}, on_complete=lambda r: fired.append(r))
    # b "fails" but a failure is still a result -> the barrier completes
    done = acc.record("b1", "b", {"ok": False, "error": "boom"}, on_complete=lambda r: fired.append(r))
    assert done is True and len(fired) == 1


def test_integration_pool_fanout_fires_once(tmp_path):
    """End-to-end with the real SubAgentPool: spawn N, accumulate, fire exactly once."""

    class _Echo:
        def run(self, spec, registry):
            return f"done:{spec.subagent_id}"

    handler = ServiceHandler(trace_dir=tmp_path / "traces")
    pool = SubAgentPool(handler, executor=_Echo(), scratch=ScratchStore())
    acc = BuildAccumulator()
    parent = handler.start_task("s1")

    specs = [SubAgentSpec(subagent_id=f"t{i}", instructions=f"task {i}") for i in range(4)]
    acc.register_build("build-X", [s.subagent_id for s in specs])

    fires: list[dict] = []
    for spec in specs:
        result = pool.spawn(spec, parent, build_id="build-X")
        acc.record("build-X", spec.subagent_id, result.model_dump(), on_complete=lambda r: fires.append(r))

    assert len(fires) == 1
    assert len(fires[0]) == 4
    assert all(v["ok"] for v in fires[0].values())
