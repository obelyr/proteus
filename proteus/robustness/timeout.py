"""Bounded execution — run work with a hard wall-clock timeout so nothing hangs.

Sub-agents and tool calls can stall (a wedged model, a slow connector). ``run_with_timeout`` runs a callable
on a daemon worker thread and gives up after ``seconds``, returning a typed ``TimedResult`` instead of
blocking forever. Python can't forcibly kill a thread, so a timed-out worker is *abandoned* (daemon → it
can't keep the process alive) and reported as ``timed_out=True``; callers treat that as a failed unit and
move on (retry / fallback / escalate). This is the "nothing hangs" guarantee for E3.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass
class TimedResult(Generic[T]):
    """Outcome of a bounded call: either a value, a timeout, or a raised error."""

    ok: bool
    value: T | None = None
    timed_out: bool = False
    error: str | None = None


def run_with_timeout(fn: Callable[[], T], seconds: float) -> TimedResult[T]:
    """Run ``fn()`` with a hard ``seconds`` timeout. Never blocks past the deadline."""
    box: dict[str, object] = {}

    def _work() -> None:
        try:
            box["value"] = fn()
        except Exception as e:  # noqa: BLE001 - capture, surface as a failed (not crashing) result
            box["error"] = repr(e)

    worker = threading.Thread(target=_work, daemon=True)
    worker.start()
    worker.join(timeout=seconds)

    if worker.is_alive():
        return TimedResult(ok=False, timed_out=True, error=f"timed out after {seconds}s")
    if "error" in box:
        return TimedResult(ok=False, error=str(box["error"]))
    return TimedResult(ok=True, value=box.get("value"))  # type: ignore[arg-type]
