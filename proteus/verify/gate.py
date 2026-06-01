"""Adversarial verification gate — PROTECTED.

The gate is where Proteus decides whether a produced result is actually correct. It is deliberately
**multi-model**: a *different* model from the one that produced the output (the ``verifier`` role —
gemma by default, vs the qwen driver) adversarially challenges the result, on top of cheap deterministic
checks. This is the "harness detects the failure" step of the north-star self-improvement loop.

Protocol (matches the build plan, D6):
  1. Run the deterministic ``EvalPrimitive`` over the build-spec ``criteria`` (objective, leakage-free).
  2. Ask the adversarial ``verifier`` model for a pass/fail + diagnosis (subjective, different model).
  3. **Pass requires both** to agree it passed. On failure, return the diagnosis so the caller can inject
     it and retry — up to ``max_retries`` (default 3). After the last failed retry → **escalate**.
  4. Write a ``Reward`` into the trace: ``verification`` component reflects pass + how few retries it took.

``verify()`` is a single-shot judgement; ``run()`` owns the retry loop, calling a caller-supplied
``produce(diagnosis)`` to regenerate the output with the prior diagnosis injected. This module is PROTECTED:
the harness may not self-edit it (the gate must stay trustworthy for the optimizer's reward to mean anything).
"""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from proteus.config import get_prompt
from proteus.llm import LLMAdapter, LLMJSONError
from proteus.primitives.eval import Criterion, EvalPrimitive
from proteus.trace import Reward, RewardComponents

MAX_RETRIES = 3


class GateOutcome(str, Enum):
    PASSED = "passed"
    ESCALATED = "escalated"


class Verdict(BaseModel):
    """One round's judgement over a candidate output."""

    model_config = ConfigDict(extra="forbid")
    passed: bool
    diagnosis: str = ""
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    deterministic_score: float = Field(default=0.0, ge=0.0, le=1.0)


class GateResult(BaseModel):
    """Outcome of running the gate (possibly across several retries)."""

    model_config = ConfigDict(extra="forbid")
    outcome: GateOutcome
    final_output: str
    attempts: int
    verdict: Verdict
    reward: Reward


class _VerifierOut(BaseModel):
    passed: bool
    diagnosis: str = ""
    confidence: float = 0.5


class VerificationGate:
    """Adversarial, multi-model gate. PROTECTED — do not let the harness self-edit this."""

    def __init__(
        self,
        adapter: LLMAdapter | None = None,
        *,
        evaluator: EvalPrimitive | None = None,
        verifier_role: str = "verifier",
        max_retries: int = MAX_RETRIES,
    ) -> None:
        if max_retries < 1:
            raise ValueError(f"max_retries must be >= 1, got {max_retries}")
        self._adapter = adapter or LLMAdapter()
        self._evaluator = evaluator or EvalPrimitive()
        self._verifier_role = verifier_role
        self._max_retries = max_retries

    # -- single-shot judgement --------------------------------------------------------------------
    def verify(self, task: str, output: str, criteria: list[Criterion]) -> Verdict:
        """Judge one candidate. Passes only if BOTH the deterministic checks and the verifier agree."""
        # Fail closed on no criteria: an unconstrained output must NOT be trivially passable (an optimizer
        # could otherwise game the reward by emitting empty criteria). A build with nothing to check fails.
        if not criteria:
            return Verdict(
                passed=False,
                diagnosis="no success criteria supplied — refusing to pass an unverifiable output",
                confidence=0.8,
                deterministic_score=0.0,
            )
        report = self._evaluator.check(output, criteria)
        det_failures = report.failures()

        # The adversarial model gets the objective failures as a hint but makes its own call.
        verdict = self._challenge(task, output, criteria, det_failures)
        # A deterministic failure is authoritative — the verifier cannot override an objective miss.
        if det_failures:
            combined_diag = "; ".join(f"{f.name}: {f.diagnosis}" for f in det_failures)
            extra = f" | verifier: {verdict.diagnosis}" if verdict.diagnosis else ""
            return Verdict(
                passed=False,
                diagnosis=f"failed criteria: {combined_diag}{extra}",
                confidence=max(verdict.confidence, 0.6),
                deterministic_score=report.score,
            )
        return Verdict(
            passed=verdict.passed,
            diagnosis=verdict.diagnosis,
            confidence=verdict.confidence,
            deterministic_score=report.score,
        )

    def _challenge(
        self,
        task: str,
        output: str,
        criteria: list[Criterion],
        det_failures: list,
    ) -> Verdict:
        """Ask the verifier model (different from the producer) to adversarially judge the output."""
        criteria_text = "\n".join(f"- {c.name}: {c.check} {c.value if c.value is not None else ''}" for c in criteria)
        hint = ""
        if det_failures:
            hint = "\n\nObjective checks already FAILED: " + "; ".join(f.name for f in det_failures)
        prompt = (
            f"TASK:\n{task}\n\nCANDIDATE OUTPUT:\n{output}\n\nSUCCESS CRITERIA:\n"
            f"{criteria_text or '(none specified — judge whether the output correctly satisfies the task)'}{hint}"
        )
        try:
            out = self._adapter.complete_json(
                prompt, _VerifierOut, role=self._verifier_role, system=get_prompt("verifier")
            )
            return Verdict(passed=out.passed, diagnosis=out.diagnosis, confidence=out.confidence)
        except LLMJSONError:
            # A verifier that can't produce a verdict must FAIL CLOSED — never pass on ambiguity.
            return Verdict(
                passed=False,
                diagnosis="verifier produced no parseable verdict; failing closed",
                confidence=0.3,
            )

    # -- retry loop -------------------------------------------------------------------------------
    def run(
        self,
        task: str,
        produce: Callable[[str | None], str],
        criteria: list[Criterion],
    ) -> GateResult:
        """Drive the gate loop: produce → verify → (inject diagnosis, retry) up to max; else escalate.

        ``produce(diagnosis)`` is called with ``None`` first, then with the prior round's diagnosis so the
        producer can correct itself. Returns a ``GateResult`` whose ``reward`` reflects pass + retry count.
        """
        diagnosis: str | None = None
        last_verdict = Verdict(passed=False, diagnosis="not run")
        last_output = ""
        attempts = 0

        for attempt in range(1, self._max_retries + 1):
            attempts = attempt
            last_output = produce(diagnosis)
            last_verdict = self.verify(task, last_output, criteria)
            if last_verdict.passed:
                return GateResult(
                    outcome=GateOutcome.PASSED,
                    final_output=last_output,
                    attempts=attempt,
                    verdict=last_verdict,
                    reward=self._reward(passed=True, attempts=attempt, score=last_verdict.deterministic_score),
                )
            diagnosis = last_verdict.diagnosis

        # Exhausted retries → escalate.
        return GateResult(
            outcome=GateOutcome.ESCALATED,
            final_output=last_output,
            attempts=attempts,
            verdict=last_verdict,
            reward=self._reward(passed=False, attempts=attempts, score=last_verdict.deterministic_score),
        )

    def run_traced(
        self,
        task: str,
        produce: Callable[[str | None], str],
        criteria: list[Criterion],
        ctx: object,
    ) -> GateResult:
        """Like ``run()`` but also writes the resulting ``Reward`` into ``ctx``'s trace collector.

        ``ctx`` is a service-handler ``TaskContext`` (duck-typed to avoid a PROTECTED cross-import here);
        its ``collector.set_reward`` records the gate verdict into the trace — the plan's requirement that
        gate pass + retry count land in the trace ``reward`` for the optimizer.
        """
        result = self.run(task, produce, criteria)
        collector = getattr(ctx, "collector", None)
        if collector is not None:
            collector.set_reward(result.reward)
        return result

    # -- reward -----------------------------------------------------------------------------------
    def _reward(self, *, passed: bool, attempts: int, score: float) -> Reward:
        """Reward = verification success scaled by how few retries it took AND how completely it passed.

        ``score`` is the deterministic criteria-pass fraction [0,1]: a partial pass earns proportionally
        less than a full pass. The retry penalty rewards passing sooner. The result is clamped to [0,1] so
        the optimizer never sees an out-of-range reward even if called with pathological ``attempts``.
        """
        if passed:
            retry_factor = 1.0 - (attempts - 1) / (self._max_retries + 1)
            verification = max(0.0, min(1.0, retry_factor)) * max(0.0, min(1.0, score))
        else:
            verification = 0.0
        verification = round(max(0.0, min(1.0, verification)), 4)
        return Reward(
            scalar=verification,
            components=RewardComponents(verification=verification, outcome=1.0 if passed else 0.0),
        )
