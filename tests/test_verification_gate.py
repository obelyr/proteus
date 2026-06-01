"""D6 acceptance: wrong output fails → retry w/ diagnosis; correct passes; trace reward populated."""

from __future__ import annotations

from proteus.primitives.eval import Criterion
from proteus.verify import GateOutcome, VerificationGate, Verdict


class _VerifierAdapter:
    """Stub verifier: complete_json returns a pre-baked pass/fail (or raises to fail closed)."""

    def __init__(self, passed=True, diagnosis="", raise_json=False):
        self._passed = passed
        self._diagnosis = diagnosis
        self._raise = raise_json

    def complete_json(self, prompt, schema, *, role="verifier", system=None, completion_options=None):
        from proteus.llm import LLMJSONError

        if self._raise:
            raise LLMJSONError("verifier confused")
        return schema.model_validate(
            {"passed": self._passed, "diagnosis": self._diagnosis, "confidence": 0.9}
        )


def _crit_contains(word):
    return [Criterion(name=f"has_{word}", check="contains", value=word)]


# -- single-shot verify ---------------------------------------------------------------------------
def test_correct_output_passes():
    gate = VerificationGate(_VerifierAdapter(passed=True))
    v = gate.verify("say paris", "The answer is Paris.", _crit_contains("Paris"))
    assert isinstance(v, Verdict) and v.passed is True
    assert v.deterministic_score == 1.0


def test_deterministic_failure_cannot_be_overridden_by_verifier():
    # verifier says pass, but the objective check fails -> gate must fail (det is authoritative)
    gate = VerificationGate(_VerifierAdapter(passed=True))
    v = gate.verify("say paris", "London", _crit_contains("Paris"))
    assert v.passed is False
    assert "Paris" in v.diagnosis


def test_verifier_rejection_fails_even_when_deterministic_passes():
    gate = VerificationGate(_VerifierAdapter(passed=False, diagnosis="not actually correct"))
    v = gate.verify("task", "Paris", _crit_contains("Paris"))
    assert v.passed is False
    assert "not actually correct" in v.diagnosis


def test_verifier_fails_closed_on_bad_json():
    gate = VerificationGate(_VerifierAdapter(raise_json=True))
    v = gate.verify("task", "Paris", _crit_contains("Paris"))
    assert v.passed is False
    assert "failing closed" in v.diagnosis


# -- retry loop -----------------------------------------------------------------------------------
def test_retry_injects_diagnosis_then_passes():
    """Wrong output first; the producer uses the injected diagnosis to fix it; gate then passes."""
    gate = VerificationGate(_VerifierAdapter(passed=True))
    seen_diagnoses = []

    def produce(diagnosis):
        seen_diagnoses.append(diagnosis)
        # first call (diagnosis=None) produces wrong output; once diagnosis arrives, fix it
        return "London" if diagnosis is None else "Paris"

    result = gate.run("say paris", produce, _crit_contains("Paris"))
    assert result.outcome == GateOutcome.PASSED
    assert result.final_output == "Paris"
    assert result.attempts == 2
    # the first diagnosis was None, the second carried the failure reason
    assert seen_diagnoses[0] is None
    assert seen_diagnoses[1] and "Paris" in seen_diagnoses[1]


def test_escalates_after_max_retries():
    gate = VerificationGate(_VerifierAdapter(passed=True))  # verifier would pass, but det never will

    def produce(diagnosis):
        return "always wrong"  # never contains the required word

    result = gate.run("say paris", produce, _crit_contains("Paris"))
    assert result.outcome == GateOutcome.ESCALATED
    assert result.attempts == 3


# -- reward ---------------------------------------------------------------------------------------
def test_reward_populated_and_scales_with_retries():
    gate = VerificationGate(_VerifierAdapter(passed=True))

    # passes on first try -> max verification reward
    r1 = gate.run("t", lambda d: "Paris", _crit_contains("Paris"))
    assert r1.reward.scalar == 1.0
    assert r1.reward.components.verification == 1.0

    # passes on 2nd try -> lower reward than first-try
    def produce(diagnosis):
        return "wrong" if diagnosis is None else "Paris"

    r2 = gate.run("t", produce, _crit_contains("Paris"))
    assert r2.outcome == GateOutcome.PASSED
    assert 0.0 < r2.reward.scalar < 1.0

    # escalation -> zero verification reward
    r3 = gate.run("t", lambda d: "wrong", _crit_contains("Paris"))
    assert r3.reward.scalar == 0.0
    assert r3.reward.components.outcome == 0.0


def test_empty_criteria_fails_closed():
    """An unconstrained output must NOT trivially pass (would let an optimizer game the reward)."""
    gate = VerificationGate(_VerifierAdapter(passed=True))
    v = gate.verify("do something", "anything at all", [])
    assert v.passed is False
    assert "no success criteria" in v.diagnosis


def test_empty_criteria_run_escalates():
    gate = VerificationGate(_VerifierAdapter(passed=True))
    result = gate.run("task", lambda d: "whatever", [])
    assert result.outcome == GateOutcome.ESCALATED
    assert result.reward.scalar == 0.0


def test_max_retries_must_be_at_least_one():
    import pytest

    with pytest.raises(ValueError):
        VerificationGate(_VerifierAdapter(), max_retries=0)


def test_reward_never_out_of_bounds_even_for_pathological_attempts():
    gate = VerificationGate(_VerifierAdapter(passed=True), max_retries=1)
    # direct call with attempts beyond max+1 must still clamp into [0,1]
    r = gate._reward(passed=True, attempts=99, score=1.0)
    assert 0.0 <= r.scalar <= 1.0
    # a partial deterministic score lowers the reward
    full = gate._reward(passed=True, attempts=1, score=1.0)
    partial = gate._reward(passed=True, attempts=1, score=0.5)
    assert partial.scalar < full.scalar
    assert 0.0 <= partial.scalar <= 1.0


def test_run_traced_writes_reward_into_trace(tmp_path):
    """The plan requires the gate to write pass + retry # into the trace reward."""
    from proteus.service_handler import ServiceHandler
    from proteus.trace import Outcome, read_traces

    handler = ServiceHandler(trace_dir=tmp_path / "traces")
    ctx = handler.start_task("s1")
    gate = VerificationGate(_VerifierAdapter(passed=True))

    result = gate.run_traced("say paris", lambda d: "Paris", _crit_contains("Paris"), ctx)
    handler.finish_task(ctx, Outcome.SUCCESS)

    assert result.outcome == GateOutcome.PASSED
    records = read_traces(tmp_path / "traces")
    rec = next(r for r in records if r.task_id == ctx.task_id)
    assert rec.reward is not None
    assert rec.reward.scalar == 1.0
    assert rec.reward.components.verification == 1.0
