"""D4 acceptance: 2 sub-agents on disjoint tasks run isolated; results in working memory; traces link."""

from __future__ import annotations

from proteus.memory import ScratchStore
from proteus.primitives import PrimitiveRegistry
from proteus.primitives.tools import ToolPrimitive
from proteus.service_handler import ServiceHandler
from proteus.subagents import SubAgentPool, SubAgentResult, SubAgentSpec
from proteus.trace import Outcome, read_traces
from pydantic import BaseModel


class _EchoExecutor:
    """Deterministic executor: echoes the instruction + which granted primitives it can see (isolation)."""

    def run(self, spec, registry):
        seen = sorted(registry.names())
        return f"[{spec.subagent_id}] did: {spec.instructions} | primitives={seen}"


class _XInput(BaseModel):
    x: int


def _pool(tmp_path, base_registry=None):
    handler = ServiceHandler(trace_dir=tmp_path / "traces")
    pool = SubAgentPool(handler, executor=_EchoExecutor(), scratch=ScratchStore(), base_registry=base_registry)
    return handler, pool


def test_two_disjoint_subagents_run_isolated(tmp_path):
    handler, pool = _pool(tmp_path)
    parent = handler.start_task("s1")

    specs = [
        SubAgentSpec(subagent_id="a", instructions="research topic A"),
        SubAgentSpec(subagent_id="b", instructions="build artifact B"),
    ]
    results = pool.spawn_all(specs, parent, build_id="build-1")

    assert [r.subagent_id for r in results] == ["a", "b"]
    assert all(isinstance(r, SubAgentResult) and r.ok for r in results)
    assert "research topic A" in results[0].output
    assert "build artifact B" in results[1].output
    # distinct child task_ids, both different from the parent
    ids = {results[0].task_id, results[1].task_id, parent.task_id}
    assert len(ids) == 3


def test_results_accumulate_in_working_memory(tmp_path):
    handler, pool = _pool(tmp_path)
    parent = handler.start_task("s1")
    pool.spawn_all(
        [
            SubAgentSpec(subagent_id="a", instructions="A"),
            SubAgentSpec(subagent_id="b", instructions="B"),
        ],
        parent,
        build_id="build-9",
    )
    stored = pool.scratch.get("build-9", "results")
    assert isinstance(stored, list) and len(stored) == 2
    assert {r["subagent_id"] for r in stored} == {"a", "b"}


def test_child_traces_link_to_parent(tmp_path):
    handler, pool = _pool(tmp_path)
    parent = handler.start_task("s1")
    handler.finish_task(parent, Outcome.SUCCESS)

    pool.spawn(SubAgentSpec(subagent_id="a", instructions="A"), parent, build_id="b1")
    pool.spawn(SubAgentSpec(subagent_id="b", instructions="B"), parent, build_id="b1")

    records = read_traces(tmp_path / "traces")
    children = [r for r in records if r.parent_task_id == parent.task_id]
    assert len(children) == 2
    # every child carries the parent link and its own id
    assert all(c.task_id != parent.task_id for c in children)


def test_capability_isolation_only_granted_primitives_visible(tmp_path):
    base = PrimitiveRegistry()
    base.register(ToolPrimitive("alpha", "a", _XInput, lambda x: {"r": x}))
    base.register(ToolPrimitive("beta", "b", _XInput, lambda x: {"r": x}))
    handler, pool = _pool(tmp_path, base_registry=base)
    parent = handler.start_task("s1")

    # sub-agent A granted only 'alpha'; B granted only 'beta'
    ra = pool.spawn(SubAgentSpec(subagent_id="a", instructions="x", granted_primitives=["alpha"]), parent, build_id="b1")
    rb = pool.spawn(SubAgentSpec(subagent_id="b", instructions="x", granted_primitives=["beta"]), parent, build_id="b1")
    assert "alpha" in ra.output and "beta" not in ra.output
    assert "beta" in rb.output and "alpha" not in rb.output


def test_subagent_failure_is_recorded_not_raised(tmp_path):
    class _BoomExecutor:
        def run(self, spec, registry):
            raise RuntimeError("subagent crashed")

    handler = ServiceHandler(trace_dir=tmp_path / "traces")
    pool = SubAgentPool(handler, executor=_BoomExecutor(), scratch=ScratchStore())
    parent = handler.start_task("s1")
    result = pool.spawn(SubAgentSpec(subagent_id="x", instructions="do"), parent, build_id="b1")
    assert result.ok is False
    assert "subagent crashed" in (result.error or "")
    # failure still recorded to scratch
    assert len(pool.scratch.get("b1", "results")) == 1
