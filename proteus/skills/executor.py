"""Skill usage path — execute a loaded skill against the available primitives to answer a message.

D3 turns a *retrieved* skill into an *answer*. ``SkillExecutor.execute`` takes a skill (loaded to its L2
body), the triggering user message, and the primitive registry the skill may draw on, and produces a
typed ``SkillResult``. The skill's markdown body is its instruction set (progressive disclosure L2): we
hand that body + the user's request to the driver model as a focused system prompt, optionally listing the
primitives the skill is allowed to use, and return the model's response.

This is deliberately the *thin* usage path: it runs an existing, verified skill — no decomposition, no
sub-agents, no gate (those are the build path, D4–D7). The handler bumps the skill's ``usage_count`` /
``failure_count`` in the sidecar so the library accrues efficacy stats (a reward component).
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from proteus.llm import LLMAdapter
from proteus.primitives.registry import PrimitiveRegistry, default_registry
from proteus.skills.loader import DisclosureLevel, LoadedSkill


class SkillUsageSpec(BaseModel):
    """The contract the supervisor emits (in ``SupervisorResponse.spec``) for a ``skill_usage`` turn."""

    model_config = ConfigDict(extra="forbid")
    skill_name: str
    inputs: dict[str, str] = Field(default_factory=dict)
    target_primitives: list[str] = Field(default_factory=list)


class SkillResult(BaseModel):
    """Outcome of running a skill against a message."""

    model_config = ConfigDict(extra="forbid")
    skill_name: str
    ok: bool
    text: str
    used_primitives: list[str] = Field(default_factory=list)


class SkillExecutor:
    """Execute a loaded skill (its L2 body as instructions) against the driver model + primitives."""

    def __init__(
        self,
        adapter: LLMAdapter | None = None,
        *,
        registry: PrimitiveRegistry | None = None,
        role: str = "driver",
    ) -> None:
        self._adapter = adapter or LLMAdapter()
        self._registry = registry or default_registry()
        self._role = role

    def execute(self, skill: LoadedSkill, message: str, spec: SkillUsageSpec | None = None) -> SkillResult:
        """Run ``skill`` to answer ``message``. Returns a typed result (``ok=False`` on model failure)."""
        if skill.level < DisclosureLevel.L2_BODY or skill.body is None:
            raise ValueError(f"skill {skill.name!r} must be loaded to L2 (body) to execute")

        target_names = list(spec.target_primitives) if spec else []
        available = self._describe_primitives(target_names)
        system = _build_system_prompt(skill, available)

        try:
            text = self._adapter.complete(message, role=self._role, system=system)
            ok = bool(text.strip())
        except Exception as e:  # noqa: BLE001 - a model failure is a failed usage, not a crash
            return SkillResult(skill_name=skill.name, ok=False, text=f"(skill execution failed: {e})")

        return SkillResult(
            skill_name=skill.name,
            ok=ok,
            text=text if ok else "(skill produced no output)",
            used_primitives=target_names,
        )

    def _describe_primitives(self, names: list[str]) -> list[str]:
        """Resolve named primitives from the registry to one-line descriptions (skipping unknown ones)."""
        out: list[str] = []
        for name in names:
            if self._registry.exists(name):
                p = self._registry.get(name)
                out.append(f"- {p.name} ({p.kind.value}): {p.describe()}")
        return out


def _build_system_prompt(skill: LoadedSkill, available_primitives: list[str]) -> str:
    parts = [
        f"You are executing the Proteus skill '{skill.name}'. Follow its instructions to handle the "
        "user's request. Respond directly with the result — no meta-commentary about the skill.",
        "\n--- SKILL INSTRUCTIONS ---\n" + (skill.body or ""),
    ]
    if available_primitives:
        parts.append(
            "\n--- AVAILABLE PRIMITIVES (you may rely on these capabilities) ---\n"
            + "\n".join(available_primitives)
        )
    return "\n".join(parts)
