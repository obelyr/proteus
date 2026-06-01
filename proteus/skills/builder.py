"""Skill build path (self-building) — decompose → spawn → accumulate → gate → package → register.

D7 is where Proteus builds a NEW capability for an unknown request. It composes the whole Milestone-D
stack into one orchestrator:

  1. **Decompose** the goal into ordered sub-tasks (planning primitive, C5).
  2. **Spawn** an isolated sub-agent per sub-task (D4) and **accumulate** their results, firing once all
     complete (D5).
  3. **Synthesize** a candidate ``SKILL.md`` body from the accumulated results, and run it through the
     **adversarial gate** (D6): the gate's ``produce(diagnosis)`` re-synthesizes with the prior diagnosis
     injected, looping up to 3 times before escalating.
  4. On a gate **pass**, **package** a standard skill folder + sidecar and **register** it in the library
     (D1/D2), marked verified with the gate score. On **escalation**, nothing is registered.

The result is a skill the harness can later resolve by *usage* (D3) instead of rebuilding — the
self-building loop. Synthesis is an injectable callable so the orchestrator is testable without a live model.
"""

from __future__ import annotations

from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field

from proteus.memory import BuildAccumulator
from proteus.primitives.eval import Criterion
from proteus.primitives.planning import PlanningPrimitive, Plan
from proteus.service_handler import TaskContext
from proteus.skills.loader import SkillFrontmatter, VerificationStatus
from proteus.skills.registry import SkillsLibrary
from proteus.subagents import SubAgentPool, SubAgentResult, SubAgentSpec
from proteus.verify import GateOutcome, VerificationGate

# A synthesizer turns (goal, accumulated sub-agent results, prior gate diagnosis) into a SKILL.md body.
Synthesizer = Callable[[str, dict[str, SubAgentResult], str | None], str]


class SkillBuildSpec(BaseModel):
    """The contract for building a new skill (the supervisor's ``skill_build`` spec)."""

    model_config = ConfigDict(extra="forbid")
    goal: str
    skill_name: str
    skill_description: str
    success_criteria: list[Criterion] = Field(default_factory=list)
    required_primitives: list[str] = Field(default_factory=list)


class SkillBuildResult(BaseModel):
    """Outcome of a skill-build attempt."""

    model_config = ConfigDict(extra="forbid")
    ok: bool
    skill_name: str
    outcome: str  # "registered" | "escalated" | "error"
    attempts: int = 0
    gate_scalar: float | None = None
    body: str | None = None
    detail: str = ""


class SkillBuilder:
    """Orchestrates the self-building loop: plan → spawn → accumulate → gate → package → register."""

    def __init__(
        self,
        *,
        planner: PlanningPrimitive,
        pool: SubAgentPool,
        gate: VerificationGate,
        library: SkillsLibrary,
        synthesizer: Synthesizer,
        accumulator: BuildAccumulator | None = None,
    ) -> None:
        self._planner = planner
        self._pool = pool
        self._gate = gate
        self._library = library
        self._synthesize = synthesizer
        self._acc = accumulator or BuildAccumulator()

    def build(self, spec: SkillBuildSpec, parent_ctx: TaskContext, *, build_id: str) -> SkillBuildResult:
        """Run the full build. Registers the skill only if the gate passes; never raises."""
        try:
            plan = self._planner.plan(spec.goal)
            results = self._run_subagents(plan, spec, parent_ctx, build_id)

            # The gate drives synthesis: each attempt re-synthesizes with the prior diagnosis injected.
            def produce(diagnosis: str | None) -> str:
                return self._synthesize(spec.goal, results, diagnosis)

            gate_result = self._gate.run_traced(spec.goal, produce, spec.success_criteria, parent_ctx)

            if gate_result.outcome is not GateOutcome.PASSED:
                return SkillBuildResult(
                    ok=False,
                    skill_name=spec.skill_name,
                    outcome="escalated",
                    attempts=gate_result.attempts,
                    gate_scalar=gate_result.reward.scalar,
                    detail="gate did not pass within the retry budget; skill not registered",
                )

            self._register(spec, gate_result.final_output, gate_result.reward.scalar)
            return SkillBuildResult(
                ok=True,
                skill_name=spec.skill_name,
                outcome="registered",
                attempts=gate_result.attempts,
                gate_scalar=gate_result.reward.scalar,
                body=gate_result.final_output,
            )
        except Exception as e:  # noqa: BLE001 - a build failure is a recorded outcome, not a crash
            parent_ctx.collector.add_error("skill_builder.build", repr(e))
            return SkillBuildResult(
                ok=False, skill_name=spec.skill_name, outcome="error", detail=repr(e)
            )

    def _run_subagents(
        self,
        plan: Plan,
        spec: SkillBuildSpec,
        parent_ctx: TaskContext,
        build_id: str,
    ) -> dict[str, SubAgentResult]:
        """Spawn one isolated sub-agent per planned sub-task; accumulate; return {subagent_id: result}."""
        specs = [
            SubAgentSpec(
                subagent_id=f"st{i}",
                instructions=st.instruction,
                role="subagent",
                granted_primitives=spec.required_primitives,
            )
            for i, st in enumerate(plan.subtasks)
        ]
        if not specs:
            return {}

        self._acc.register_build(build_id, [s.subagent_id for s in specs])
        collected: dict[str, SubAgentResult] = {}

        def on_complete(results: dict) -> None:
            collected.update(results)

        for sa_spec in specs:
            result = self._pool.spawn(sa_spec, parent_ctx, build_id=build_id)
            self._acc.record(build_id, sa_spec.subagent_id, result, on_complete=on_complete)
        return collected or self._acc.results(build_id)

    def _register(self, spec: SkillBuildSpec, body: str, gate_scalar: float) -> None:
        """Package the verified skill into the library and mark it verified with its gate score."""
        self._library.register(
            SkillFrontmatter(name=spec.skill_name, description=spec.skill_description),
            body,
        )
        self._library.update_verification(
            spec.skill_name, VerificationStatus.VERIFIED, gate_score=gate_scalar
        )
