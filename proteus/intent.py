"""Fast deterministic intent gate for choosing chat lane vs agent lane.

This gate is intentionally non-LLM. It protects ordinary conversation latency from the heavier
router/supervisor control plane, while still escalating build/config/tool requests into the harness.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

IntentMode = Literal["conversation", "agent"]
IntentRequestType = Literal["question", "build", "config", "conversation", "feedback"]


@dataclass(frozen=True)
class IntentDecision:
    """The cheap lane decision made before any model call."""

    mode: IntentMode
    request_type: IntentRequestType
    confidence: float
    reason: str


_SIMPLE_CHAT = {
    "hi",
    "hello",
    "hey",
    "yo",
    "thanks",
    "thank you",
    "test",
    "testing",
    "ping",
}
_AGENT_EXACT = {
    "proceed",
    "ok proceed",
    "okay proceed",
    "go ahead",
    "do it",
    "yes do it",
    "ship it",
}
_QUESTION_RE = re.compile(
    r"^(what|why|how|is|are|am|can|could|should|would|does|do|did|tell|explain|compare)\b"
)
_FEEDBACK_RE = re.compile(
    r"\b(too slow|slow|broken|worked|works|doesn't work|does not work|better|worse|nice|"
    r"good|bad|wild|not great|great)\b"
)
_EXPLICIT_AGENT_RE = re.compile(
    r"\b("
    r"implement|edit|modify|patch|refactor|wire|add|remove|delete|rename|migrate|"
    r"create|build|scaffold|generate|write|fix|debug|install|upgrade|update|change|"
    r"set|lower|raise|tune|run|execute|test|lint|format|commit|push|deploy|open|"
    r"click|screenshot|inspect"
    r")\b"
)
_REQUEST_AGENT_RE = re.compile(
    r"\b("
    r"can you|could you|please|let's|lets|i need you to|i want you to"
    r")\b.*\b("
    r"implement|edit|modify|patch|refactor|create|build|write|fix|run|test|install|"
    r"update|change|set|commit|open|click|use"
    r")\b"
)
_CONFIG_RE = re.compile(
    r"\b(config|configure|setting|settings|model routing|models\.yaml|prompt|timeout|"
    r"temperature|max[_ -]?output|token cap|websocket|server)\b"
)
_TOOL_RE = re.compile(
    r"\b(tool|primitive|connector|mcp|cua|computer use|browser|filesystem|file|repo|"
    r"codebase|terminal|shell|database|api|endpoint|test suite)\b"
)


class IntentGate:
    """Classify whether a turn should be conversational or agentic."""

    def classify(self, text: str) -> IntentDecision:
        raw = text.strip()
        if not raw:
            return IntentDecision("conversation", "conversation", 0.99, "empty_message")

        clean = _clean(raw)
        if clean in _SIMPLE_CHAT:
            return IntentDecision("conversation", "conversation", 0.98, "simple_chat")

        if clean in _AGENT_EXACT:
            return IntentDecision("agent", "build", 0.86, "explicit_continuation")

        if _REQUEST_AGENT_RE.search(clean):
            return _agent_decision(clean, 0.93, "explicit_agent_request")

        question_like = bool(_QUESTION_RE.search(clean) or raw.endswith("?"))
        action_like = bool(_EXPLICIT_AGENT_RE.search(clean))
        tool_or_code_context = bool(_TOOL_RE.search(clean))
        config_context = bool(_CONFIG_RE.search(clean))

        if action_like and (not question_like or tool_or_code_context or config_context):
            return _agent_decision(clean, 0.88, "action_request")

        if question_like:
            request_type: IntentRequestType = "question"
            if _FEEDBACK_RE.search(clean):
                request_type = "feedback"
            return IntentDecision("conversation", request_type, 0.86, "question_or_discussion")

        if _FEEDBACK_RE.search(clean):
            return IntentDecision("conversation", "feedback", 0.8, "feedback")

        if len(clean.split()) <= 4:
            return IntentDecision("conversation", "conversation", 0.75, "short_chat")

        return IntentDecision("conversation", "conversation", 0.68, "default_conversation")


def _agent_decision(clean: str, confidence: float, reason: str) -> IntentDecision:
    if _CONFIG_RE.search(clean):
        request_type: IntentRequestType = "config"
    else:
        request_type = "build"
    return IntentDecision("agent", request_type, confidence, reason)


def _clean(text: str) -> str:
    return re.sub(r"[^a-z0-9_./#:+-]+", " ", text.lower()).strip()
