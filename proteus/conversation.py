"""Fast conversational response lane."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from proteus.config import get_prompt
from proteus.context import MAX_HISTORY_TURNS
from proteus.llm import LLMAdapter

_MAX_TURN_CHARS = 1000
_CONVERSATION_COMPLETION_OPTIONS = {
    "reasoning_effort": "none",
    "max_completion_tokens": 768,
}


class ConversationResponder:
    """Generate normal chat responses without invoking router/supervisor."""

    def __init__(self, adapter: LLMAdapter | None = None) -> None:
        self._adapter = adapter or LLMAdapter()

    def stream(self, text: str, history: Sequence[dict[str, str]]) -> Iterator[str]:
        """Yield assistant text chunks for one conversational turn."""
        yield from self._adapter.stream(
            _messages_for(text, history),
            role="conversation",
            system=get_prompt("conversation"),
            completion_options=_CONVERSATION_COMPLETION_OPTIONS,
        )


def _messages_for(text: str, history: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    recent = history[-MAX_HISTORY_TURNS:]
    messages = [
        {"role": turn["role"], "content": _truncate(turn["text"])}
        for turn in recent
        if turn.get("role") in {"user", "assistant"} and turn.get("text")
    ]
    messages.append({"role": "user", "content": _truncate(text)})
    return messages


def _truncate(text: str, n: int = _MAX_TURN_CHARS) -> str:
    text = text.strip()
    return text if len(text) <= n else text[:n] + "..."
