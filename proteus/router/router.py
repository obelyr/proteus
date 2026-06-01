"""Router — classifies an incoming chat message into a typed RouterResponse.

Uses the Proteus LLM adapter (`router` role → qwen by default) with schema-validated JSON. Skill/primitive
existence is resolved against registries (injected; defaults to "nothing exists yet" for the slice). The
router never solves the task — it only classifies so the supervisor can decide.
"""

from __future__ import annotations

from collections.abc import Callable

from pydantic import BaseModel, Field

from proteus.config import get_prompt
from proteus.llm import LLMAdapter, LLMJSONError
from proteus.signals import RouterResponse


class _RouterLLMOut(BaseModel):
    """What we ask the model for (existence flags are filled in by registries, not the model)."""

    request_type: str = Field(description="question|build|config|conversation|feedback")
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    involves_skill: bool = False
    skill_name: str | None = None
    involves_primitive: bool = False
    primitive_name: str | None = None


_VALID_TYPES = {"question", "build", "config", "conversation", "feedback"}
_ROUTER_COMPLETION_OPTIONS = {
    "reasoning_effort": "none",
    "max_completion_tokens": 96,
}

# Registry probes: name -> exists?. Default to "nothing exists yet" (the slice has no registries).
ExistsFn = Callable[[str], bool]


def _never(_name: str) -> bool:
    return False


class Router:
    def __init__(
        self,
        adapter: LLMAdapter | None = None,
        *,
        skill_exists: ExistsFn = _never,
        primitive_exists: ExistsFn = _never,
    ) -> None:
        self._adapter = adapter or LLMAdapter()
        self._skill_exists = skill_exists
        self._primitive_exists = primitive_exists

    def route(self, text: str, *, session_id: str | None = None) -> RouterResponse:
        """Classify ``text``. Falls back to a low-confidence ``question`` if the model misbehaves."""
        prompt = get_prompt("router")
        try:
            out = self._adapter.complete_json(
                f"Message to classify:\n{text}",
                _RouterLLMOut,
                role="router",
                system=prompt,
                completion_options=_ROUTER_COMPLETION_OPTIONS,
            )
            request_type = out.request_type if out.request_type in _VALID_TYPES else "question"
            skill_name = out.skill_name
            primitive_name = out.primitive_name
            involves_skill = out.involves_skill
            involves_primitive = out.involves_primitive
            confidence = out.confidence
        except LLMJSONError:
            # Robust fallback — never crash the bus on a bad model reply.
            request_type, confidence = "question", 0.2
            skill_name = primitive_name = None
            involves_skill = involves_primitive = False

        return RouterResponse(
            session_id=session_id,
            request_type=request_type,  # type: ignore[arg-type]
            confidence=confidence,
            involves_skill=involves_skill,
            skill_name=skill_name,
            skill_exists=self._skill_exists(skill_name) if skill_name else False,
            involves_primitive=involves_primitive,
            primitive_name=primitive_name,
            primitive_exists=self._primitive_exists(primitive_name) if primitive_name else False,
        )
