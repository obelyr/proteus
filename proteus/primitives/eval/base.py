"""Eval primitive — define success criteria and check an output against them.

``EvalPrimitive`` turns a set of ``Criterion`` objects into a repeatable, **deterministic** check over a
candidate output, returning a typed ``EvalReport`` (per-criterion pass/fail + diagnosis + overall score).

Determinism is deliberate. The seam invariants (and the meta-harness ``ONBOARDING.md``) warn that a flaky
reward yields garbage optimization, so the baseline eval uses cheap, reproducible predicates — substring,
regex, non-empty, numeric-range, JSON-parseable, and arbitrary callables — rather than an LLM judge. The
*adversarial* model-vs-model judgement is a separate concern handled by the verification gate (D6); this
primitive is the objective, leakage-free half that the gate's criteria and the demo evals are scored on.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from proteus.primitives.base import Primitive, PrimitiveKind
from proteus.primitives.registry import PrimitiveRegistry, default_registry

CHECK_TYPES = ("contains", "regex", "non_empty", "numeric_range", "json_parses", "predicate")


class Criterion(BaseModel):
    """One checkable success criterion.

    ``check``: which deterministic test. ``value``: the test's parameter (substring, pattern, ``[lo, hi]``
    range, etc.) — unused for ``non_empty``/``json_parses``. ``weight``: contribution to the overall score.
    ``predicate``: a Python callable ``(output) -> bool`` for the ``predicate`` check (not serialized).
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
    name: str
    check: str = Field(description="|".join(CHECK_TYPES))
    value: Any = None
    weight: float = Field(default=1.0, gt=0.0)
    predicate: Callable[[str], bool] | None = Field(default=None, exclude=True)


class CriterionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    passed: bool
    diagnosis: str = ""


class EvalReport(BaseModel):
    """Outcome of checking an output against all criteria."""

    model_config = ConfigDict(extra="forbid")
    passed: bool
    score: float = Field(ge=0.0, le=1.0, description="weighted fraction of criteria passed")
    results: list[CriterionResult] = Field(default_factory=list)

    def failures(self) -> list[CriterionResult]:
        return [r for r in self.results if not r.passed]


class EvalPrimitive(Primitive):
    """Define criteria, then check outputs against them deterministically."""

    kind = PrimitiveKind.EVAL

    def __init__(
        self,
        name: str = "evaluator",
        description: str = "Checks an output against deterministic success criteria.",
    ) -> None:
        self.name = name
        self._description = description

    def describe(self) -> str:
        return self._description

    def check(self, output: str, criteria: list[Criterion]) -> EvalReport:
        """Check ``output`` against every criterion. Empty criteria → vacuously passing (score 1.0)."""
        if not criteria:
            return EvalReport(passed=True, score=1.0, results=[])

        results: list[CriterionResult] = []
        total_weight = sum(c.weight for c in criteria)
        earned = 0.0
        for c in criteria:
            ok, diag = _evaluate(output, c)
            if ok:
                earned += c.weight
            results.append(CriterionResult(name=c.name, passed=ok, diagnosis="" if ok else diag))

        score = earned / total_weight if total_weight else 1.0
        return EvalReport(passed=all(r.passed for r in results), score=score, results=results)

    def register(self, registry: PrimitiveRegistry | None = None) -> EvalPrimitive:
        (registry or default_registry()).register(self)
        return self


def _evaluate(output: str, c: Criterion) -> tuple[bool, str]:
    """Run one criterion's deterministic check. Returns ``(passed, diagnosis_if_failed)``."""
    if c.check == "contains":
        needle = str(c.value)
        return (needle in output, f"expected output to contain {needle!r}")
    if c.check == "regex":
        return (
            re.search(str(c.value), output) is not None,
            f"expected output to match /{c.value}/",
        )
    if c.check == "non_empty":
        return (bool(output.strip()), "expected non-empty output")
    if c.check == "numeric_range":
        lo, hi = c.value
        num = _first_number(output)
        if num is None:
            return False, "expected a number in the output"
        return (lo <= num <= hi, f"expected a number in [{lo}, {hi}], got {num}")
    if c.check == "json_parses":
        try:
            json.loads(output)
            return True, ""
        except (json.JSONDecodeError, TypeError):
            return False, "expected output to be valid JSON"
    if c.check == "predicate":
        if c.predicate is None:
            return False, "predicate criterion has no callable"
        try:
            return (bool(c.predicate(output)), "predicate returned False")
        except Exception as e:  # noqa: BLE001 - a throwing predicate is a failed check, not a crash
            return False, f"predicate raised {e!r}"
    return False, f"unknown check type {c.check!r}"


_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _first_number(text: str) -> float | None:
    m = _NUM_RE.search(text)
    return float(m.group()) if m else None
