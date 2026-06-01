"""Supervisor — chooses a solution_type and emits a spec.

For Milestone B only ``direct_response`` and ``clarification_request`` are wired; other solution types are
recognized but raise ``NotImplementedError`` until their milestone. Uses the `supervisor` role (qwen).
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from proteus.config import get_prompt
from proteus.context import SupervisorPayload
from proteus.llm import LLMAdapter, LLMJSONError
from proteus.signals import SupervisorResponse

_WIRED = {"direct_response", "clarification_request"}
_KNOWN = _WIRED | {"skill_usage", "skill_build", "computer_use", "compound"}
_SUPERVISOR_COMPLETION_OPTIONS = {
    "reasoning_effort": "none",
    "max_completion_tokens": 768,
}


class _SupervisorLLMOut(BaseModel):
    solution_type: str = Field(description="direct_response|clarification_request")
    # For direct_response:
    response: str | None = None
    # For clarification_request:
    questions: list[str] = Field(default_factory=list)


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
        except LLMJSONError:
            # Fallback: if the model can't produce valid JSON, ask for clarification rather than guess.
            solution_type = "clarification_request"
            response = None
            questions = ["I couldn't parse the request — could you rephrase what you need?"]

        if solution_type not in _KNOWN:
            solution_type = "direct_response"
            response = response or "I'm not sure how to handle that yet."

        if solution_type not in _WIRED:
            raise NotImplementedError(
                f"solution_type {solution_type!r} is recognized but not wired until its milestone"
            )

        spec: dict = {}
        if solution_type == "direct_response":
            spec = {"response": response or ""}
        elif solution_type == "clarification_request":
            spec = {"questions": questions or ["Could you clarify what you'd like?"]}

        return SupervisorResponse(
            solution_type=solution_type,  # type: ignore[arg-type]
            spec=spec,
        )
