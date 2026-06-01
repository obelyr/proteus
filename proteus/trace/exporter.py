"""TraceExporter — the OpenHands EventLog subscriber that materializes TraceRecords.

PROTECTED. THE SEAM's runtime half. It does two things:

1. Provides a per-task collector the service handler drives directly (router/supervisor/resolution-tier
   decisions, the outcome, reward) — these are *Proteus-level* and never appear as OpenHands events.
2. Provides a ``ConversationCallbackType`` callback that normalizes native OpenHands events
   (Action/Observation/Message/etc.) into the same record.

Invariants enforced here:
- A record cannot be written without a non-empty ``harness_version`` (no untagged traces).
- Writing is idempotent per ``task_id`` (re-finishing the same task overwrites its single JSONL line by
  task_id on read; we append but readers dedupe by last-wins — see ``read_traces``).
- ``parent_task_id`` is preserved so sub-agent / compound trees reconstruct.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from proteus.trace.record import (
    ActionRec,
    Decision,
    DecisionKind,
    ErrorRec,
    ObservationRec,
    Outcome,
    Reward,
    TraceRecord,
)

DEFAULT_TRACE_DIR = Path("traces")


class TraceCollector:
    """Accumulates one task's trace, then writes it. Thread-safe for step appends."""

    def __init__(self, task_id: str, harness_version: str, **kw: Any) -> None:
        if not harness_version:
            raise ValueError("refusing to create a trace with empty harness_version (seam invariant)")
        self._lock = threading.Lock()
        self._step = 0
        self.record = TraceRecord(task_id=task_id, harness_version=harness_version, **kw)
        self.record.timing.started_at = time.time()

    def _next_step(self) -> int:
        self._step += 1
        return self._step

    # -- Proteus-level decisions (the seam gap) -------------------------------------------------------
    def add_decision(self, kind: DecisionKind, detail: dict[str, Any] | None = None) -> None:
        with self._lock:
            detail = detail or {}
            self.record.decisions.append(
                Decision(kind=kind, detail=detail, step=self._next_step())
            )
            # Mirror the resolution tier onto Timing so the outer loop can read it as a first-class
            # efficiency field (not only by scanning decisions). The decision remains the ordered record.
            if kind is DecisionKind.RESOLUTION_TIER and "tier" in detail:
                self.record.timing.resolution_tier = detail["tier"]

    def add_action(self, name: str, args: dict[str, Any] | None = None) -> None:
        with self._lock:
            self.record.actions.append(ActionRec(name=name, args=args or {}, step=self._next_step()))

    def add_observation(self, summary: str) -> None:
        with self._lock:
            self.record.observations.append(ObservationRec(summary=summary, step=self._next_step()))

    def add_error(self, where: str, message: str) -> None:
        with self._lock:
            self.record.errors.append(ErrorRec(where=where, message=message, step=self._next_step()))

    def set_input(self, **fields: Any) -> None:
        with self._lock:
            self.record.input.update(fields)

    def set_outcome(self, outcome: Outcome, response_digest: str | None = None) -> None:
        with self._lock:
            self.record.outcome = outcome
            if response_digest is not None:
                self.record.response_digest = response_digest[:500]

    def set_reward(self, reward: Reward) -> None:
        with self._lock:
            self.record.reward = reward

    # -- native OpenHands events ----------------------------------------------------------------------
    def ingest_event(self, event: Any) -> None:
        """Normalize an OpenHands Event into action/observation/error rows (best-effort, never raises)."""
        try:
            kind = type(event).__name__
            if "ActionEvent" in kind:
                name = getattr(getattr(event, "action", None), "kind", None) or "action"
                self.add_action(str(name))
            elif "ObservationEvent" in kind:
                self.add_observation(_short(str(getattr(event, "observation", event))))
            elif "AgentErrorEvent" in kind or "ConversationErrorEvent" in kind:
                self.add_error("agent", _short(str(event)))
            # MessageEvent / SystemPromptEvent / Condensation are intentionally not recorded as
            # actions; they show up via decisions + response_digest.
        except Exception as e:  # pragma: no cover - defensive: tracing must never break a run
            self.add_error("trace.ingest_event", repr(e))

    def callback(self):
        """Return a ConversationCallbackType-compatible callable bound to this collector."""

        def _cb(event: Any) -> None:
            self.ingest_event(event)

        return _cb

    # -- write ----------------------------------------------------------------------------------------
    def write(self, trace_dir: Path | str = DEFAULT_TRACE_DIR) -> Path:
        """Append this record as one JSONL line. Returns the file path."""
        if not self.record.harness_version:
            raise ValueError("refusing to write untagged trace (seam invariant)")
        d = Path(trace_dir)
        d.mkdir(parents=True, exist_ok=True)
        path = d / "traces.jsonl"
        with self._lock:
            # Stamp end-timing ONCE (first write wins) so re-writing the same collector yields an
            # identical record — the idempotent-replay seam invariant (a later re-finish must not
            # perturb wall-clock fields the optimizer reads).
            if self.record.timing.ended_at is None:
                ended_at = time.time()
                self.record.timing.ended_at = ended_at
                if self.record.timing.started_at is not None:
                    self.record.timing.latency_s = ended_at - self.record.timing.started_at
            line = self.record.model_dump_json()
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        return path


def read_traces(trace_dir: Path | str = DEFAULT_TRACE_DIR) -> list[TraceRecord]:
    """Read all trace records, last-wins per task_id (idempotent view of an append-only log)."""
    path = Path(trace_dir) / "traces.jsonl"
    if not path.is_file():
        return []
    by_task: dict[str, TraceRecord] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = TraceRecord.model_validate_json(line)
        by_task[rec.task_id] = rec  # last-wins
    return list(by_task.values())


def _short(s: str, n: int = 300) -> str:
    s = s.replace("\n", " ").strip()
    return s if len(s) <= n else s[:n] + "…"


__all__ = ["TraceCollector", "read_traces", "DecisionKind", "Outcome", "DEFAULT_TRACE_DIR"]
