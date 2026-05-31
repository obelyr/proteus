"""Service handler — the event bus + task/trace lifecycle (the 'heart').

PROTECTED: the harness may NOT self-edit this package.

Responsibilities:
- Own sessions (conversation history) and tasks.
- Route signals by ``SignalType`` to registered handlers (``register_handler`` / ``dispatch``); malformed
  raw signals are bounced back as ``SchemaError`` (never raised through the bus).
- Per task, create a ``TraceCollector`` tagged with ``harness_version()`` at task start (frozen for the
  task) and **emit Proteus-level decision events** (router / supervisor / resolution-tier) into it — the
  seam's critical gap, since these are not native OpenHands events.

Top-level orchestration (router → supervisor → solution) runs here via the Proteus LLM adapter; OpenHands
``Conversation``/EventLog is introduced per-agent-run starting at Milestone C/D.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from proteus.config import harness_version
from proteus.signals import SchemaError, Signal, SignalType, validate
from proteus.signals.protocol import _Base
from proteus.trace import DEFAULT_TRACE_DIR, DecisionKind, Outcome, TraceCollector

HandlerFn = Callable[[Signal, "TaskContext"], Any]


@dataclass
class Session:
    """One chat session: id + rolling history of {role, text} turns."""

    session_id: str
    history: list[dict[str, str]] = field(default_factory=list)

    def add_turn(self, role: str, text: str) -> None:
        self.history.append({"role": role, "text": text})


@dataclass
class TaskContext:
    """Scope for one task: a trace collector + session linkage. Passed to every handler."""

    task_id: str
    session: Session
    collector: TraceCollector
    parent_task_id: str | None = None

    # convenience decision-emitters (write straight into the trace = the seam gap)
    def record_router(self, detail: dict[str, Any]) -> None:
        self.collector.add_decision(DecisionKind.ROUTER, detail)

    def record_supervisor(self, detail: dict[str, Any]) -> None:
        self.collector.add_decision(DecisionKind.SUPERVISOR, detail)

    def record_resolution_tier(self, tier: str) -> None:
        self.collector.add_decision(DecisionKind.RESOLUTION_TIER, {"tier": tier})


class ServiceHandler:
    """The event bus + task lifecycle. PROTECTED core."""

    def __init__(self, trace_dir: Path | str = DEFAULT_TRACE_DIR) -> None:
        self._handlers: dict[SignalType, HandlerFn] = {}
        self._sessions: dict[str, Session] = {}
        self._trace_dir = Path(trace_dir)

    # -- registration / dispatch ----------------------------------------------------------------------
    def register_handler(self, signal_type: SignalType, fn: HandlerFn) -> None:
        self._handlers[signal_type] = fn

    def dispatch(self, signal: Signal | dict[str, Any], ctx: TaskContext) -> Any | SchemaError:
        """Route a signal to its registered handler.

        Accepts a typed Signal or a raw dict (validated first). Returns the handler's result, or a
        ``SchemaError`` if the raw signal is malformed / no handler is registered (bounce-back, no raise).
        """
        if isinstance(signal, dict):
            result = validate(signal)
            if isinstance(result, SchemaError):
                ctx.collector.add_error("dispatch.validate", result.message)
                return result
            signal = result
        if not isinstance(signal, _Base):
            return SchemaError(f"not a signal: {type(signal).__name__}")
        handler = self._handlers.get(signal.type)
        if handler is None:
            err = SchemaError(
                f"no handler registered for {signal.type.value}",
                hint=f"registered: {[t.value for t in self._handlers]}",
                signal_type=signal.type.value,
            )
            ctx.collector.add_error("dispatch.no_handler", err.message)
            return err
        return handler(signal, ctx)

    # -- session / task lifecycle ---------------------------------------------------------------------
    def get_session(self, session_id: str) -> Session:
        if session_id not in self._sessions:
            self._sessions[session_id] = Session(session_id=session_id)
        return self._sessions[session_id]

    def start_task(self, session_id: str, *, parent_task_id: str | None = None) -> TaskContext:
        """Begin a task: new id + a TraceCollector tagged with the current harness_version (frozen)."""
        session = self.get_session(session_id)
        task_id = uuid.uuid4().hex[:12]
        collector = TraceCollector(
            task_id=task_id,
            harness_version=harness_version(),
            session_id=session_id,
            parent_task_id=parent_task_id,
        )
        return TaskContext(
            task_id=task_id,
            session=session,
            collector=collector,
            parent_task_id=parent_task_id,
        )

    def finish_task(
        self,
        ctx: TaskContext,
        outcome: Outcome,
        response_digest: str | None = None,
    ) -> Path:
        """Finalize: set outcome + write the trace JSONL. Returns the trace file path."""
        ctx.collector.set_outcome(outcome, response_digest)
        return ctx.collector.write(self._trace_dir)
