"""Fallback chain — try recovery strategies in order until one succeeds, recording each failure.

When a capability fails (a skill errors, a tool 500s), the harness shouldn't give up at the first miss. The
plan's recovery order for a failed skill is: **retry → rebuild → CUA → ask user**. ``FallbackChain`` encodes
that as an ordered list of named strategies, each a callable returning a ``FallbackOutcome``; the chain runs
them in order, stops at the first success, and records every attempt (so the trace shows what was tried).

Strategies are injectable callables (modularity rule) so the chain is testable without live models, and the
exact ladder (which strategies, in what order) is configurable per failure type. ``ask_user`` is the terminal
strategy — it always "succeeds" by surfacing a question, so the chain never silently dead-ends.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class FallbackOutcome:
    """Result of one fallback strategy."""

    ok: bool
    output: str = ""
    detail: str = ""


@dataclass
class FallbackAttempt:
    """A record of one strategy attempt (kept for the trace)."""

    strategy: str
    ok: bool
    detail: str = ""


@dataclass
class FallbackResult:
    """The chain's overall result: which strategy resolved it (if any) + the full attempt log."""

    resolved: bool
    resolving_strategy: str | None
    output: str
    attempts: list[FallbackAttempt] = field(default_factory=list)


# A strategy takes the failure context and returns an outcome.
Strategy = Callable[[str], FallbackOutcome]


class FallbackChain:
    """Runs named recovery strategies in order until one succeeds; records every attempt."""

    def __init__(self, strategies: list[tuple[str, Strategy]]) -> None:
        if not strategies:
            raise ValueError("a fallback chain needs at least one strategy")
        self._strategies = strategies

    @property
    def order(self) -> list[str]:
        return [name for name, _ in self._strategies]

    def run(self, failure_context: str) -> FallbackResult:
        """Try each strategy in order; stop at the first success. Always returns (never raises)."""
        attempts: list[FallbackAttempt] = []
        for name, strategy in self._strategies:
            try:
                outcome = strategy(failure_context)
            except Exception as e:  # noqa: BLE001 - a throwing strategy is a failed attempt, try the next
                attempts.append(FallbackAttempt(strategy=name, ok=False, detail=repr(e)))
                continue
            attempts.append(FallbackAttempt(strategy=name, ok=outcome.ok, detail=outcome.detail))
            if outcome.ok:
                return FallbackResult(
                    resolved=True,
                    resolving_strategy=name,
                    output=outcome.output,
                    attempts=attempts,
                )
        return FallbackResult(resolved=False, resolving_strategy=None, output="", attempts=attempts)


def skill_failure_chain(
    *,
    retry: Strategy,
    rebuild: Strategy,
    cua: Strategy,
    ask_user: Strategy,
) -> FallbackChain:
    """The plan's skill-failure recovery ladder: retry → rebuild → CUA → ask user (terminal)."""
    return FallbackChain(
        [
            ("retry", retry),
            ("rebuild", rebuild),
            ("cua", cua),
            ("ask_user", ask_user),
        ]
    )
