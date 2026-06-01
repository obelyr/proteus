"""Build accumulator — collect N sub-agent results and fire exactly once when all are in.

D4 spawns sub-agents that each write a typed result into a ``ScratchStore`` keyed by ``build_id``. D5 adds
the *completion barrier*: register a build with the set of sub-task ids it expects, record each result as
it arrives (success or failure), and fire an ``on_complete`` callback **exactly once** — the moment the
last expected result lands. The handler uses this to know when a fan-out is done and the gate (D6) /
synthesis can run.

Keyed by ``build_id`` and guarded by a lock so concurrent sub-agent completions can't double-fire or race
the barrier. Compound-scoped builds (Milestone E) reuse the same accumulator with a chain-scoped id.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class _BuildState:
    expected: set[str]
    results: dict[str, Any] = field(default_factory=dict)
    fired: bool = False


class BuildAccumulator:
    """Tracks expected sub-task ids per build; fires ``on_complete`` once when all results are in."""

    def __init__(self) -> None:
        self._builds: dict[str, _BuildState] = {}
        self._lock = threading.Lock()

    def register_build(self, build_id: str, expected_ids: list[str]) -> None:
        """Declare the set of sub-task ids a build is waiting on. Re-registering resets the build."""
        if not expected_ids:
            raise ValueError("a build must expect at least one sub-task")
        with self._lock:
            self._builds[build_id] = _BuildState(expected=set(expected_ids))

    def record(
        self,
        build_id: str,
        subagent_id: str,
        result: Any,
        *,
        on_complete: Callable[[dict[str, Any]], None] | None = None,
    ) -> bool:
        """Record one sub-task result. Returns True iff THIS call completed the build (fires once).

        ``on_complete`` (if given) is invoked with the full ``{subagent_id: result}`` map at completion,
        exactly once. Results for ids the build didn't expect are ignored (kept out of the barrier).
        """
        with self._lock:
            state = self._builds.get(build_id)
            if state is None:
                raise KeyError(f"unknown build_id {build_id!r}; call register_build first")
            if subagent_id not in state.expected:
                return False
            state.results[subagent_id] = result
            complete = not state.fired and state.expected <= set(state.results)
            if complete:
                state.fired = True
                snapshot = dict(state.results)
            else:
                snapshot = None

        # Fire outside the lock so the callback can't deadlock on the accumulator.
        if snapshot is not None and on_complete is not None:
            on_complete(snapshot)
        return snapshot is not None

    def is_complete(self, build_id: str) -> bool:
        with self._lock:
            state = self._builds.get(build_id)
            return bool(state and state.expected <= set(state.results))

    def results(self, build_id: str) -> dict[str, Any]:
        with self._lock:
            state = self._builds.get(build_id)
            return dict(state.results) if state else {}

    def pending(self, build_id: str) -> set[str]:
        """Sub-task ids still outstanding for a build."""
        with self._lock:
            state = self._builds.get(build_id)
            return set(state.expected - set(state.results)) if state else set()

    def clear(self, build_id: str) -> None:
        with self._lock:
            self._builds.pop(build_id, None)
