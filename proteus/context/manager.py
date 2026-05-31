"""Context manager — task state machine, history access, and supervisor payload assembly.

Produces a *bounded* payload for the supervisor (no full-history dumps — modularity rule). The router's
advice goes in; a focused, typed payload comes out. State transitions are validated so the orchestration
can't skip steps silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from proteus.service_handler import Session
from proteus.signals import RouterResponse


class TaskState(str, Enum):
    IDLE = "idle"
    ROUTING = "routing"
    SUPERVISING = "supervising"
    BUILDING = "building"
    VERIFYING = "verifying"
    RESPONDING = "responding"
    DONE = "done"


# Allowed transitions. Anything not listed raises (catches orchestration bugs early).
_TRANSITIONS: dict[TaskState, set[TaskState]] = {
    TaskState.IDLE: {TaskState.ROUTING},
    TaskState.ROUTING: {TaskState.SUPERVISING, TaskState.RESPONDING},
    TaskState.SUPERVISING: {TaskState.BUILDING, TaskState.RESPONDING, TaskState.ROUTING},
    TaskState.BUILDING: {TaskState.VERIFYING, TaskState.RESPONDING},
    TaskState.VERIFYING: {TaskState.BUILDING, TaskState.RESPONDING},
    TaskState.RESPONDING: {TaskState.DONE},
    TaskState.DONE: set(),
}


class StateError(RuntimeError):
    """Raised on an illegal task-state transition."""


class TaskStateMachine:
    """Tracks one task's lifecycle state with validated transitions."""

    def __init__(self) -> None:
        self.state = TaskState.IDLE
        self.history: list[TaskState] = [TaskState.IDLE]

    def to(self, target: TaskState) -> None:
        allowed = _TRANSITIONS[self.state]
        if target not in allowed:
            raise StateError(f"illegal transition {self.state.value} -> {target.value}")
        self.state = target
        self.history.append(target)


# Keep payloads bounded: only the last N turns reach the supervisor.
MAX_HISTORY_TURNS = 12
MAX_TURN_CHARS = 1000


@dataclass
class SupervisorPayload:
    """The focused, typed context the supervisor reasons over (no raw dumps)."""

    user_message: str
    router: RouterResponse
    recent_history: list[dict[str, str]] = field(default_factory=list)
    available_primitives: list[str] = field(default_factory=list)
    skill_matches: list[str] = field(default_factory=list)
    harness_version: str | None = None

    def to_prompt_context(self) -> str:
        """Render a compact text block for the supervisor prompt."""
        lines = [f"USER MESSAGE: {self.user_message}", ""]
        lines.append(
            "ROUTER: "
            f"type={self.router.request_type} conf={self.router.confidence:.2f} "
            f"skill={self.router.skill_name or '-'}(exists={self.router.skill_exists}) "
            f"primitive={self.router.primitive_name or '-'}(exists={self.router.primitive_exists})"
        )
        if self.available_primitives:
            lines.append("PRIMITIVES: " + ", ".join(self.available_primitives))
        if self.skill_matches:
            lines.append("SKILL MATCHES: " + ", ".join(self.skill_matches))
        if self.recent_history:
            lines.append("")
            lines.append("RECENT HISTORY:")
            for turn in self.recent_history:
                lines.append(f"  {turn['role']}: {turn['text']}")
        return "\n".join(lines)


def assemble_payload(
    user_message: str,
    router: RouterResponse,
    session: Session,
    *,
    available_primitives: list[str] | None = None,
    skill_matches: list[str] | None = None,
    harness_version: str | None = None,
) -> SupervisorPayload:
    """Build a bounded supervisor payload from router advice + recent session history."""
    recent = [
        {"role": t["role"], "text": _truncate(t["text"])}
        for t in session.history[-MAX_HISTORY_TURNS:]
    ]
    return SupervisorPayload(
        user_message=_truncate(user_message),
        router=router,
        recent_history=recent,
        available_primitives=available_primitives or [],
        skill_matches=skill_matches or [],
        harness_version=harness_version,
    )


def input_digest(user_message: str, router: RouterResponse) -> dict[str, Any]:
    """A compact digest for the trace's ``input`` field (not a full dump — seam rule)."""
    return {
        "message": _truncate(user_message, 300),
        "request_type": router.request_type,
        "confidence": router.confidence,
        "involves_skill": router.involves_skill,
        "involves_primitive": router.involves_primitive,
    }


def _truncate(text: str, n: int = MAX_TURN_CHARS) -> str:
    text = text.strip()
    return text if len(text) <= n else text[:n] + "…"
