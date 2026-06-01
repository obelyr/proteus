"""D7 acceptance: unknown message → build+verify+register a Skill; re-asking resolves via usage, not rebuild."""

from __future__ import annotations

from proteus.memory import ScratchStore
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
from proteus.verify import VerificationGate


# -- stubs ----------------------------------------------------------------------------------------
class _PlanAdapter:
    """Drives PlanningPrimitive: returns a fixed 2-subtask decomposition."""

    def complete_json(self, prompt, schema, *, role="driver", system=None, completion_options=None):
        return schema.model_validate(
            {
                "subtasks": [
                    {"title": "research", "instruction": "gather facts", "kind": "research"},
                    {"title": "assemble", "instruction": "assemble the skill body", "kind": "build"},
                ]
            }
        )


class _EchoExecutor:
    def run(self, spec, registry):
        return f"result-of-{spec.subagent_id}"


class _VerifierAdapter:
    def __init__(self, passed=True):
        self._passed = passed

    def complete_json(self, prompt, schema, *, role="verifier", system=None, completion_options=None):
        return schema.model_validate({"passed": self._passed, "diagnosis": "", "confidence": 0.9})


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


def _synth_good(goal, results, diagnosis):
    # Always include the required keyword so the gate's deterministic criterion passes.
    return f"# Built Skill\n\nHandles: {goal}\nKEYWORD present. Built from {len(results)} sub-results.\n"


def _make_builder(tmp_path, *, verifier_passed=True, synthesizer=_synth_good):
    handler = ServiceHandler(trace_dir=tmp_path / "traces")
    pool = SubAgentPool(handler, executor=_EchoExecutor(), scratch=ScratchStore())
    gate = VerificationGate(_VerifierAdapter(passed=verifier_passed))
    library = SkillsLibrary(_FakeEmbedder(), library_dir=tmp_path / "skills", db_path=":memory:")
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
        goal="convert temperatures between units",
        skill_name="temp-converter",
        skill_description="Convert a temperature between Celsius and Fahrenheit",
        success_criteria=[Criterion(name="has_keyword", check="contains", value="KEYWORD")],
    )


# -- the headline acceptance ----------------------------------------------------------------------
def test_build_verify_register_then_resolve_via_usage(tmp_path):
    handler, builder, library = _make_builder(tmp_path)
    parent = handler.start_task("s1")

    result = builder.build(_spec(), parent, build_id="b1")
    assert result.ok is True
    assert result.outcome == "registered"
    assert result.gate_scalar and result.gate_scalar > 0

    # the skill is now in the library, marked verified
    sk = library.get("temp-converter", level=DisclosureLevel.L1_DESCRIPTION)
    assert sk is not None
    assert sk.meta.verification == VerificationStatus.VERIFIED
    assert sk.meta.version_history == [] or sk.meta.version_history is not None

    # re-asking would now RESOLVE VIA USAGE (D3): a search surfaces it, so no rebuild needed
    matches = [s.name for s in library.search("convert temperature units", k=3)]
    assert "temp-converter" in matches


def test_gate_failure_escalates_without_registering(tmp_path):
    # verifier rejects -> gate escalates after retries -> skill must NOT be registered
    handler, builder, library = _make_builder(tmp_path, verifier_passed=False)
    parent = handler.start_task("s1")

    result = builder.build(_spec(), parent, build_id="b1")
    assert result.ok is False
    assert result.outcome == "escalated"
    assert library.get("temp-converter") is None
    assert "temp-converter" not in library.names()


def test_build_records_gate_reward_in_trace(tmp_path):
    from proteus.trace import Outcome, read_traces

    handler, builder, library = _make_builder(tmp_path)
    parent = handler.start_task("s1")
    builder.build(_spec(), parent, build_id="b1")
    handler.finish_task(parent, Outcome.SUCCESS)

    rec = next(r for r in read_traces(tmp_path / "traces") if r.task_id == parent.task_id)
    assert rec.reward is not None and rec.reward.scalar > 0


def test_synthesizer_receives_diagnosis_on_retry(tmp_path):
    """A first synthesis that misses the keyword should be retried with the gate's diagnosis injected."""
    seen = []

    def flaky_synth(goal, results, diagnosis):
        seen.append(diagnosis)
        return "missing the word" if diagnosis is None else "now with KEYWORD included"

    handler, builder, library = _make_builder(tmp_path, synthesizer=flaky_synth)
    parent = handler.start_task("s1")
    result = builder.build(_spec(), parent, build_id="b1")

    assert result.ok is True
    assert result.attempts == 2
    assert seen[0] is None and seen[1] is not None  # diagnosis injected on the 2nd attempt


def test_subagents_ran_and_accumulated(tmp_path):
    handler, builder, library = _make_builder(tmp_path)
    parent = handler.start_task("s1")
    builder.build(_spec(), parent, build_id="b1")
    # 2 sub-agents (from the 2-subtask plan) wrote results into scratch under the build id
    stored = builder._pool.scratch.get("b1", "results")
    assert isinstance(stored, list) and len(stored) == 2
