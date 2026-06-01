"""North-star DEMO 3: skill-build self-improvement loop (hermetic).

A broken build strategy makes the skill builder produce a skill body that fails the adversarial gate (it
escalates after the max retries) → the outer loop improves the build strategy (the editable knob) → the
SAME build now produces a body that passes the gate and the skill is registered, verified.

Hermetic: the "build strategy" is a synthesizer whose behavior depends on an on-disk strategy flag in the
editable set; before improvement it omits a required element (gate fails 3× → escalates, nothing registered),
after improvement it includes it (gate passes → skill registered + marked verified). Uses the real
SkillBuilder (plan→spawn→accumulate→gate→register) and the real apply-step.
"""

from __future__ import annotations

from proteus.memory import ScratchStore
from proteus.meta import ConfigApplyStep, EditProposal, hash_dir
from proteus.primitives.eval import Criterion
from proteus.primitives.planning import PlanningPrimitive
from proteus.service_handler import ServiceHandler
from proteus.skills import (
    DisclosureLevel,
    SkillBuilder,
    SkillBuildSpec,
    SkillsLibrary,
    VerificationStatus,
)
from proteus.subagents import SubAgentPool
from proteus.verify import GateOutcome, VerificationGate


class _PlanAdapter:
    def complete_json(self, prompt, schema, *, role="driver", system=None, completion_options=None):
        return schema.model_validate(
            {"subtasks": [{"title": "build", "instruction": "assemble the skill", "kind": "build"}]}
        )


class _Echo:
    def run(self, spec, registry):
        return f"part:{spec.subagent_id}"


class _PassVerifier:
    def complete_json(self, prompt, schema, *, role="verifier", system=None, completion_options=None):
        return schema.model_validate({"passed": True, "diagnosis": "", "confidence": 0.9})


class _FakeEmbedder:
    name = "fake"
    dim = 8

    def embed(self, texts):
        out = []
        for t in texts:
            v = [0.0] * 8
            for i, ch in enumerate(t.lower()):
                if ch.isalpha():
                    v[(ord(ch) - 97) % 8] += 1.0
            n = sum(x * x for x in v) ** 0.5 or 1.0
            out.append([x / n for x in v])
        return out


_REQUIRED = "VERIFIED_CAPABILITY"
_GOOD_STRATEGY = "INCLUDE_CAPABILITY_MARKER"


def _make_builder(tmp_path, editable):
    """A SkillBuilder whose synthesizer reads the on-disk build strategy from the editable set."""
    handler = ServiceHandler(trace_dir=tmp_path / "traces")
    pool = SubAgentPool(handler, executor=_Echo(), scratch=ScratchStore())
    gate = VerificationGate(_PassVerifier())
    library = SkillsLibrary(_FakeEmbedder(), library_dir=tmp_path / "skills", db_path=":memory:")
    strategy_file = editable / "prompts" / "planning.md"

    def synthesizer(goal, results, diagnosis):
        strategy = strategy_file.read_text(encoding="utf-8")
        # the improved strategy makes the body include the required marker; the broken one omits it
        if _GOOD_STRATEGY in strategy:
            return f"# Skill\n\n{_REQUIRED}: handles {goal} from {len(results)} parts.\n"
        return f"# Skill\n\nHandles {goal} from {len(results)} parts (incomplete).\n"

    builder = SkillBuilder(
        planner=PlanningPrimitive(_PlanAdapter()),
        pool=pool,
        gate=gate,
        library=library,
        synthesizer=synthesizer,
    )
    return handler, builder, library


def _spec():
    return SkillBuildSpec(
        goal="produce a verified capability",
        skill_name="capability-skill",
        skill_description="A capability that must be verified before use",
        success_criteria=[Criterion(name="has_marker", check="contains", value=_REQUIRED)],
    )


def test_demo3_skill_build_self_improves(tmp_path):
    editable = tmp_path / "editable"
    (editable / "prompts").mkdir(parents=True)
    strategy_file = editable / "prompts" / "planning.md"
    strategy_file.write_text("Build the skill however.", encoding="utf-8")  # broken strategy

    apply_step = ConfigApplyStep(editable_dir=editable)
    before_version = hash_dir(editable)

    # ---- BEFORE: build with the broken strategy -> gate fails -> escalate, nothing registered ----
    handler, builder, library = _make_builder(tmp_path, editable)
    parent = handler.start_task("s1")
    before = builder.build(_spec(), parent, build_id="b1")
    assert before.ok is False
    assert before.outcome == "escalated"
    assert before.attempts == 3  # failed the gate the full retry budget
    assert library.get("capability-skill") is None  # NOT registered

    # ---- OUTER LOOP: improve the build strategy (editable knob), apply (version bump) ----
    proposal = EditProposal(
        path="prompts/planning.md",
        new_content=_GOOD_STRATEGY + ": always include the verified-capability marker in the skill body.",
        rationale="broken build omitted the required capability marker; force it",
    )
    applied = apply_step.apply(proposal, approved=True)
    assert applied.applied is True
    after_version = hash_dir(editable)
    assert before_version != after_version  # visible harness_version bump

    # ---- AFTER: same build with the improved strategy -> gate passes -> skill registered+verified ----
    handler2, builder2, library2 = _make_builder(tmp_path, editable)
    parent2 = handler2.start_task("s2")
    after = builder2.build(_spec(), parent2, build_id="b2")
    assert after.ok is True
    assert after.outcome == "registered"
    sk = library2.get("capability-skill", level=DisclosureLevel.L1_DESCRIPTION)
    assert sk is not None and sk.meta.verification == VerificationStatus.VERIFIED


def test_demo3_broken_strategy_escalates_three_times(tmp_path):
    """Confirm the failure is the gate escalating after 3 retries (the plan's '3x' condition)."""
    editable = tmp_path / "editable"
    (editable / "prompts").mkdir(parents=True)
    (editable / "prompts" / "planning.md").write_text("broken", encoding="utf-8")

    handler, builder, library = _make_builder(tmp_path, editable)
    parent = handler.start_task("s1")
    result = builder.build(_spec(), parent, build_id="b1")
    assert result.outcome == "escalated" and result.attempts == 3


def test_demo3_gate_outcome_enum_is_escalated_on_fail(tmp_path):
    """The gate itself escalates (not just the builder) when the body never satisfies criteria."""
    gate = VerificationGate(_PassVerifier())
    result = gate.run("task", lambda d: "no marker here", [Criterion(name="m", check="contains", value=_REQUIRED)])
    assert result.outcome == GateOutcome.ESCALATED
    assert result.attempts == 3
