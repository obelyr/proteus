"""Sub-agent pool — spawn isolated, spec-driven sub-agents whose traces link to the parent.

A sub-agent handles ONE sub-task in isolation. Isolation here means, per sub-agent:
  - its own **child ``TaskContext``** created via ``ServiceHandler.start_task(parent_task_id=...)`` — so its
    trace is a separate, well-formed ``TraceRecord`` linked to the parent (the optimizer sees full trees);
  - its own **scoped ``PrimitiveRegistry``** holding only the primitives it was granted (not the global set);
  - its own LLM call through the ``subagent`` role of the adapter.

Execution strategy is pluggable behind ``SubAgentExecutor`` (modularity rule). The default
``AdapterSubAgentExecutor`` runs the sub-task instruction as a single ``subagent``-role completion and
returns a typed JSON ``SubAgentResult`` — matching the project's lean decision (typed JSON results +
EventLog/scratch as working memory) and keeping the pool hermetically testable. A heavier backend that
drives an OpenHands ``LocalConversation`` per sub-agent (with ``parent_llm.model_copy`` + ``reset_metrics``
for metric isolation and an isolated workspace) can be dropped in later without touching callers.

Results are written to a ``ScratchStore`` keyed by ``build_id`` — the working-memory accumulation slot that
D5 fires on once all sub-tasks of a build complete.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from proteus.llm import LLMAdapter
from proteus.memory import ScratchStore
from proteus.primitives.registry import PrimitiveRegistry, default_registry
from proteus.service_handler import ServiceHandler, TaskContext
from proteus.trace import Outcome


class SubAgentSpec(BaseModel):
    """What one sub-agent is asked to do, and the capabilities it is granted (isolation boundary)."""

    model_config = ConfigDict(extra="forbid")
    subagent_id: str
    instructions: str
    role: str = "subagent"
    granted_primitives: list[str] = Field(default_factory=list)


class SubAgentResult(BaseModel):
    """Typed result of one sub-agent run (shape matches the ``SubagentComplete.result`` contract)."""

    model_config = ConfigDict(extra="forbid")
    subagent_id: str
    ok: bool
    output: str
    error: str | None = None
    task_id: str | None = None  # the child trace's task_id (links to parent via parent_task_id)


class SubAgentExecutor(Protocol):
    """Anything that can run a sub-agent spec against a scoped registry and return text."""

    def run(self, spec: SubAgentSpec, registry: PrimitiveRegistry) -> str: ...


class AdapterSubAgentExecutor:
    """Default executor: one ``subagent``-role completion, told which primitives it may rely on."""

    def __init__(self, adapter: LLMAdapter | None = None) -> None:
        self._adapter = adapter or LLMAdapter()

    def run(self, spec: SubAgentSpec, registry: PrimitiveRegistry) -> str:
        available = [
            f"- {registry.get(n).name} ({registry.get(n).kind.value}): {registry.get(n).describe()}"
            for n in spec.granted_primitives
            if registry.exists(n)
        ]
        system = (
            f"You are a Proteus sub-agent ({spec.role}). Complete ONLY the task below and return its "
            "result directly — no preamble."
        )
        if available:
            system += "\n\nAvailable primitives:\n" + "\n".join(available)
        return self._adapter.complete(spec.instructions, role=spec.role, system=system)


class SubAgentPool:
    """Spawns isolated sub-agents; links their traces to the parent; accumulates results in scratch."""

    def __init__(
        self,
        handler: ServiceHandler,
        *,
        executor: SubAgentExecutor | None = None,
        scratch: ScratchStore | None = None,
        base_registry: PrimitiveRegistry | None = None,
        timeout_s: float | None = None,
    ) -> None:
        self._handler = handler
        self._executor = executor or AdapterSubAgentExecutor()
        self._scratch = scratch or ScratchStore()
        self._base_registry = base_registry or default_registry()
        # A wedged sub-agent (stalled model/tool) is bounded so a fan-out can't hang (E3).
        self._timeout_s = timeout_s

    @property
    def scratch(self) -> ScratchStore:
        return self._scratch

    def _scoped_registry(self, spec: SubAgentSpec) -> PrimitiveRegistry:
        """A fresh registry holding ONLY the primitives this sub-agent was granted (capability isolation)."""
        scoped = PrimitiveRegistry()
        for name in spec.granted_primitives:
            if self._base_registry.exists(name):
                scoped.register(self._base_registry.get(name))
        return scoped

    def _run_executor(self, spec: SubAgentSpec, registry: PrimitiveRegistry) -> str:
        """Run the executor, bounded by ``timeout_s`` if set (a wedged sub-agent can't hang the fan-out)."""
        if self._timeout_s is None:
            return self._executor.run(spec, registry)
        from proteus.robustness import run_with_timeout

        timed = run_with_timeout(lambda: self._executor.run(spec, registry), self._timeout_s)
        if timed.timed_out:
            raise TimeoutError(timed.error or f"sub-agent {spec.subagent_id} timed out")
        if not timed.ok:
            raise RuntimeError(timed.error or "sub-agent execution failed")
        return timed.value or ""

    def spawn(
        self,
        spec: SubAgentSpec,
        parent_ctx: TaskContext,
        *,
        build_id: str,
    ) -> SubAgentResult:
        """Run one sub-agent in isolation; record a child trace; store the result in scratch under build_id."""
        child = self._handler.start_task(
            parent_ctx.session.session_id, parent_task_id=parent_ctx.task_id
        )
        child.collector.set_input(subagent_id=spec.subagent_id, role=spec.role, build_id=build_id)
        child.record_resolution_tier("subagent")
        registry = self._scoped_registry(spec)

        try:
            output = self._run_executor(spec, registry)
            ok = bool(output.strip())
            child.collector.add_action("subagent.run", {"subagent_id": spec.subagent_id})
            child.collector.add_observation(output[:500])
            result = SubAgentResult(
                subagent_id=spec.subagent_id,
                ok=ok,
                output=output if ok else "",
                error=None if ok else "empty output",
                task_id=child.task_id,
            )
            self._handler.finish_task(
                child, Outcome.SUCCESS if ok else Outcome.FAILED, response_digest=output[:200]
            )
        except TimeoutError as e:
            child.collector.add_error("subagent.timeout", repr(e))
            result = SubAgentResult(
                subagent_id=spec.subagent_id, ok=False, output="", error=repr(e), task_id=child.task_id
            )
            self._handler.finish_task(child, Outcome.FAILED, response_digest=repr(e))
        except Exception as e:  # noqa: BLE001 - a sub-agent failure is a recorded outcome, not a crash
            child.collector.add_error("subagent.run", repr(e))
            result = SubAgentResult(
                subagent_id=spec.subagent_id, ok=False, output="", error=repr(e), task_id=child.task_id
            )
            self._handler.finish_task(child, Outcome.FAILED, response_digest=repr(e))

        self._scratch.append(build_id, "results", result.model_dump())
        return result

    def spawn_all(
        self,
        specs: list[SubAgentSpec],
        parent_ctx: TaskContext,
        *,
        build_id: str,
    ) -> list[SubAgentResult]:
        """Run several disjoint sub-agents (sequentially; each isolated). Returns results in order."""
        return [self.spawn(spec, parent_ctx, build_id=build_id) for spec in specs]
