"""C4 acceptance: memory primitive condenses long history without losing task state; scratch store.

Hermetic: drives compression by *event count* (policy ``max_size``) and stubs the condenser's single
LLM-calling seam (``_generate_condensation``), so no Ollama/network is needed. A live-Ollama variant of
the summary path is exercised at the Milestone-B/D integration runs, not here.
"""

from __future__ import annotations

import pytest

from openhands.sdk import LLM, Message, TextContent
from openhands.sdk.context.view import View
from openhands.sdk.event import MessageEvent
from openhands.sdk.event.condenser import Condensation

from proteus.memory import ScratchStore
from proteus.primitives import PrimitiveKind, PrimitiveRegistry
from proteus.primitives.memory import CompressionPolicy, MemoryPrimitive


def _event(i: int) -> MessageEvent:
    role = "user" if i % 2 == 0 else "assistant"
    return MessageEvent(
        source="user" if role == "user" else "agent",
        llm_message=Message(role=role, content=[TextContent(text=f"event number {i} body")]),
    )


def _stub_llm() -> LLM:
    return LLM(usage_id="memory", model="ollama/qwen3.6:35b-mlx", base_url="http://localhost:11434")


def _make_memory(max_size: int = 10, keep_first: int = 2) -> MemoryPrimitive:
    mem = MemoryPrimitive(
        "working_memory",
        "compress history",
        _stub_llm(),
        CompressionPolicy(max_size=max_size, keep_first=keep_first),
    )

    # Stub the only LLM-calling seam so the test is hermetic.
    def fake_gen(forgotten_events, summary_offset, max_event_str_length=None):
        return Condensation(
            forgotten_event_ids={e.id for e in forgotten_events},
            summary=f"SUMMARY of {len(forgotten_events)} events",
            summary_offset=summary_offset,
            llm_response_id="fake-resp-1",
        )

    mem.condenser._generate_condensation = fake_gen  # type: ignore[method-assign]
    return mem


# -- primitive identity + policy ------------------------------------------------------------------
def test_memory_is_a_memory_primitive():
    mem = _make_memory()
    assert mem.kind == PrimitiveKind.MEMORY
    assert "compress" in mem.describe().lower()
    assert mem.policy.max_size == 10 and mem.policy.keep_first == 2


def test_policy_rejects_bad_values():
    with pytest.raises(Exception):
        CompressionPolicy(max_size=0)


def test_register_into_registry():
    reg = PrimitiveRegistry()
    _make_memory().register(reg)
    assert reg.exists("working_memory")
    assert reg.get("working_memory").kind == PrimitiveKind.MEMORY
    assert "working_memory" in reg.names(PrimitiveKind.MEMORY)


# -- compression behavior -------------------------------------------------------------------------
def test_short_history_not_condensed():
    mem = _make_memory(max_size=10)
    events = [_event(i) for i in range(6)]
    assert mem.should_condense(events) is False
    view, cond = mem.compress(events)
    assert cond is None
    assert isinstance(view, View)
    assert len(view) == 6


def test_long_history_condenses_and_shrinks():
    mem = _make_memory(max_size=10, keep_first=2)
    events = [_event(i) for i in range(12)]
    assert mem.should_condense(events) is True

    view, cond = mem.compress(events)
    assert isinstance(cond, Condensation)
    assert cond.summary and "SUMMARY" in cond.summary
    # The resulting view is smaller than the raw history.
    assert len(view) < len(events)
    # Some events were actually forgotten.
    assert len(cond.forgotten_event_ids) > 0


def test_condensation_preserves_task_state():
    """The first ``keep_first`` events (task framing) must never be forgotten."""
    mem = _make_memory(max_size=10, keep_first=2)
    events = [_event(i) for i in range(12)]
    _, cond = mem.compress(events)
    assert cond is not None
    kept_first_ids = {events[0].id, events[1].id}
    assert kept_first_ids.isdisjoint(cond.forgotten_event_ids)
    # summary is inserted at/after the preserved prefix
    assert cond.summary_offset is not None and cond.summary_offset >= 2


# -- scratch store ---------------------------------------------------------------------------------
def test_scratch_put_get_namespacing():
    s = ScratchStore()
    s.put("build-1", "k", 123)
    s.put("build-2", "k", 456)
    assert s.get("build-1", "k") == 123
    assert s.get("build-2", "k") == 456
    assert s.get("build-1", "missing", "d") == "d"
    assert s.has("build-1", "k") and not s.has("build-1", "nope")


def test_scratch_append_and_clear():
    s = ScratchStore()
    assert s.append("b", "results", "r1") == ["r1"]
    assert s.append("b", "results", "r2") == ["r1", "r2"]
    assert s.items("b") == {"results": ["r1", "r2"]}
    s.clear("b")
    assert s.items("b") == {}
    assert "b" not in s.scopes()
