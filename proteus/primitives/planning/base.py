"""Planning primitive — decompose a goal into an ordered list of typed sub-task specs.

``PlanningPrimitive.plan(goal)`` asks the driver model (via the LLM adapter + the editable ``planning``
prompt) for an ordered decomposition, validates it into a typed ``Plan`` of ``SubTask`` specs, and returns
it. Each sub-task carries enough for Milestone D's sub-agent pool to act on it: a title, an instruction,
the kind of work, ``depends_on`` indices for ordering, and per-task success criteria.

The decomposition **prompt is editable config** — it is exactly the tunable surface the outer loop rewrites
in self-improvement demo #2 (task decomposition). Like the router/supervisor, planning degrades gracefully:
a model that can't produce valid JSON yields a single-step fallback plan rather than crashing the bus.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from proteus.config import get_prompt
from proteus.llm import LLMAdapter, LLMJSONError
from proteus.primitives.base import Primitive, PrimitiveKind
from proteus.primitives.registry import PrimitiveRegistry, default_registry

# The kinds of work a sub-task can be — drives which sub-agent/primitive resolves it at D4/D8.
SUBTASK_KINDS = ("research", "build", "connector", "skill_author", "answer")


class SubTask(BaseModel):
    """One ordered unit of a decomposed goal."""

    model_config = ConfigDict(extra="forbid")
    title: str = Field(description="short imperative label")
    instruction: str = Field(description="what the sub-agent should actually do")
    kind: str = Field(default="build", description="|".join(SUBTASK_KINDS))
    depends_on: list[int] = Field(
        default_factory=list,
        description="indices (0-based) of earlier sub-tasks this one depends on",
    )
    success_criteria: list[str] = Field(default_factory=list)


class Plan(BaseModel):
    """An ordered decomposition of a goal into sub-tasks."""

    model_config = ConfigDict(extra="forbid")
    goal: str
    subtasks: list[SubTask] = Field(default_factory=list)

    def is_valid(self) -> bool:
        """A plan is valid when it has ≥1 sub-task and every ``depends_on`` index is a real earlier task."""
        if not self.subtasks:
            return False
        for i, st in enumerate(self.subtasks):
            for dep in st.depends_on:
                if dep < 0 or dep >= len(self.subtasks) or dep == i:
                    return False
        return True


class _PlanLLMOut(BaseModel):
    """What we ask the model for — just the sub-task list (goal is echoed by us)."""

    model_config = ConfigDict(extra="forbid")
    subtasks: list[SubTask] = Field(default_factory=list)


class PlanningPrimitive(Primitive):
    """Goal → ordered ``Plan`` of typed sub-tasks, via the driver model + editable planning prompt."""

    kind = PrimitiveKind.PLANNING

    def __init__(
        self,
        adapter: LLMAdapter | None = None,
        *,
        name: str = "planner",
        description: str = "Decomposes a goal into an ordered list of typed sub-task specs.",
        role: str = "driver",
    ) -> None:
        self.name = name
        self._description = description
        self._adapter = adapter or LLMAdapter()
        self._role = role

    def describe(self) -> str:
        return self._description

    def plan(self, goal: str) -> Plan:
        """Decompose ``goal``. On unparseable model output, fall back to a single-step plan."""
        prompt = get_prompt("planning")
        try:
            out = self._adapter.complete_json(
                f"Goal to decompose:\n{goal}",
                _PlanLLMOut,
                role=self._role,
                system=prompt,
            )
            plan = Plan(goal=goal, subtasks=_sanitize(out.subtasks))
            if not plan.is_valid():
                return _fallback_plan(goal)
            return plan
        except LLMJSONError:
            return _fallback_plan(goal)

    def register(self, registry: PrimitiveRegistry | None = None) -> PlanningPrimitive:
        (registry or default_registry()).register(self)
        return self


def _sanitize(subtasks: list[SubTask]) -> list[SubTask]:
    """Coerce model output into well-formed sub-tasks: clamp kinds, drop out-of-range deps."""
    cleaned: list[SubTask] = []
    for i, st in enumerate(subtasks):
        kind = st.kind if st.kind in SUBTASK_KINDS else "build"
        deps = [d for d in st.depends_on if 0 <= d < len(subtasks) and d != i]
        cleaned.append(
            st.model_copy(update={"kind": kind, "depends_on": sorted(set(deps))})
        )
    return cleaned


def _fallback_plan(goal: str) -> Plan:
    """A trivial but valid single-step plan, used when the model can't produce a usable decomposition."""
    return Plan(
        goal=goal,
        subtasks=[
            SubTask(
                title="address the goal directly",
                instruction=goal,
                kind="build",
                success_criteria=["the stated goal is satisfied"],
            )
        ],
    )
