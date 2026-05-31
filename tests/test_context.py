"""B3 acceptance: task state machine transitions + bounded payload assembly."""

from __future__ import annotations

import pytest

from proteus.context import (
    MAX_HISTORY_TURNS,
    StateError,
    TaskState,
    TaskStateMachine,
    assemble_payload,
    input_digest,
)
from proteus.service_handler import Session
from proteus.signals import RouterResponse


def test_legal_transitions():
    sm = TaskStateMachine()
    sm.to(TaskState.ROUTING)
    sm.to(TaskState.SUPERVISING)
    sm.to(TaskState.RESPONDING)
    sm.to(TaskState.DONE)
    assert sm.state == TaskState.DONE
    assert sm.history[0] == TaskState.IDLE


def test_illegal_transition_raises():
    sm = TaskStateMachine()
    with pytest.raises(StateError):
        sm.to(TaskState.DONE)  # idle -> done not allowed


def test_build_verify_loop_allowed():
    sm = TaskStateMachine()
    sm.to(TaskState.ROUTING)
    sm.to(TaskState.SUPERVISING)
    sm.to(TaskState.BUILDING)
    sm.to(TaskState.VERIFYING)
    sm.to(TaskState.BUILDING)  # retry loop
    sm.to(TaskState.VERIFYING)
    sm.to(TaskState.RESPONDING)
    assert sm.state == TaskState.RESPONDING


def _router(**kw):
    base = dict(request_type="question", confidence=0.9)
    base.update(kw)
    return RouterResponse(**base)


def test_payload_is_bounded():
    session = Session(session_id="s1")
    for i in range(50):
        session.add_turn("user", f"turn {i} " + "x" * 5000)
    payload = assemble_payload("now answer this", _router(), session)
    assert len(payload.recent_history) == MAX_HISTORY_TURNS
    # each turn truncated
    assert all(len(t["text"]) <= 1001 for t in payload.recent_history)


def test_payload_prompt_context_contains_router_and_message():
    session = Session(session_id="s1")
    payload = assemble_payload(
        "build me a thing",
        _router(request_type="build", involves_skill=True, skill_name="pdf", skill_exists=False),
        session,
        available_primitives=["tools", "mcp"],
        skill_matches=["pdf-extract"],
    )
    text = payload.to_prompt_context()
    assert "build me a thing" in text
    assert "type=build" in text
    assert "pdf-extract" in text
    assert "tools" in text


def test_input_digest_compact():
    d = input_digest("a" * 1000, _router(request_type="feedback", confidence=0.3))
    assert d["request_type"] == "feedback"
    assert len(d["message"]) <= 301
