"""Supervisor — chooses a solution_type and emits a spec.

Wired solution types: ``direct_response``, ``clarification_request`` (B), and ``skill_usage`` (D3 — use an
existing, matched skill). The rest (``skill_build``/``computer_use``/``compound``) are recognized but raise
``NotImplementedError`` until their milestone. Uses the `supervisor` role (qwen).
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from proteus.config import get_prompt
from proteus.context import SupervisorPayload
from proteus.llm import LLMAdapter, LLMJSONError
from proteus.signals import SupervisorResponse

_WIRED = {"direct_response", "clarification_request", "skill_usage"}
_KNOWN = _WIRED | {"skill_build", "computer_use", "compound"}
_SUPERVISOR_COMPLETION_OPTIONS = {
    "reasoning_effort": "none",
    "max_completion_tokens": 768,
}


class _SupervisorLLMOut(BaseModel):
    solution_type: str = Field(description="direct_response|clarification_request|skill_usage")
    # For direct_response:
    response: str | None = None
    # For clarification_request:
    questions: list[str] = Field(default_factory=list)
    # For skill_usage: which matched skill to use (must be one of the payload's SKILL MATCHES).
    skill_name: str | None = None


class Supervisor:
    def __init__(self, adapter: LLMAdapter | None = None) -> None:
        self._adapter = adapter or LLMAdapter()

    def decide(self, payload: SupervisorPayload) -> SupervisorResponse:
        """Decide the solution for this turn. Raises NotImplementedError for not-yet-wired types."""
        prompt = get_prompt("supervisor")
        try:
            out = self._adapter.complete_json(
                payload.to_prompt_context(),
                _SupervisorLLMOut,
                role="supervisor",
                system=prompt,
                completion_options=_SUPERVISOR_COMPLETION_OPTIONS,
            )
            solution_type = out.solution_type
            response = out.response
            questions = out.questions
            skill_name = out.skill_name
        except LLMJSONError:
            # Fallback: if the model can't produce valid JSON, ask for clarification rather than guess.
            solution_type = "clarification_request"
            response = None
            questions = ["I couldn't parse the request — could you rephrase what you need?"]
            skill_name = None

        if solution_type not in _KNOWN:
            solution_type = "direct_response"
            response = response or "I'm not sure how to handle that yet."

        # skill_usage is only valid for a skill the context actually matched — otherwise the model is
        # guessing; fall back to a direct response rather than dispatching a nonexistent skill.
        if solution_type == "skill_usage" and (not skill_name or skill_name not in payload.skill_matches):
            solution_type = "direct_response"
            response = response or "I don't have a matching skill for that yet."

        if solution_type not in _WIRED:
            raise NotImplementedError(
                f"solution_type {solution_type!r} is recognized but not wired until its milestone"
            )

        spec: dict = {}
        if solution_type == "direct_response":
            spec = {"response": response or ""}
        elif solution_type == "clarification_request":
            spec = {"questions": questions or ["Could you clarify what you'd like?"]}
        elif solution_type == "skill_usage":
            spec = {"skill_name": skill_name}

        return SupervisorResponse(
            solution_type=solution_type,  # type: ignore[arg-type]
            spec=spec,
        )
