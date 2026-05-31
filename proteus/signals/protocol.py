"""Signal type enum, per-signal Pydantic models, and the validation layer.

PROTECTED. Adding a new signal = add a ``SignalType`` member + a model + an entry in ``SIGNAL_MODELS``.
Tests assert every enum member has a model, so omissions fail loudly.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class SignalType(str, Enum):
    USER_MESSAGE = "user_message"
    ROUTER_RESPONSE = "router_response"
    SUPERVISOR_RESPONSE = "supervisor_response"
    SUBAGENT_SPAWN = "subagent_spawn"
    SUBAGENT_COMPLETE = "subagent_complete"
    SUBAGENT_FAILED = "subagent_failed"
    VERIFICATION_PASSED = "verification_passed"
    VERIFICATION_FAILED = "verification_failed"
    SKILL_REGISTERED = "skill_registered"
    PRIMITIVE_REGISTERED = "primitive_registered"
    COMPOUND_STEP = "compound_step"
    CLARIFICATION_REQUEST = "clarification_request"
    DIRECT_RESPONSE = "direct_response"
    TIMEOUT = "timeout"


class _Base(BaseModel):
    """Common base. ``type`` is the discriminator; ``session_id``/``task_id`` thread through the seam."""

    model_config = ConfigDict(extra="forbid")
    session_id: str | None = None
    task_id: str | None = None


# -- user/router/supervisor ---------------------------------------------------------------------------


class UserMessage(_Base):
    type: Literal[SignalType.USER_MESSAGE] = SignalType.USER_MESSAGE
    text: str


class RouterResponse(_Base):
    type: Literal[SignalType.ROUTER_RESPONSE] = SignalType.ROUTER_RESPONSE
    request_type: Literal["question", "build", "config", "conversation", "feedback"]
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    involves_skill: bool = False
    skill_name: str | None = None
    skill_exists: bool = False
    involves_primitive: bool = False
    primitive_name: str | None = None
    primitive_exists: bool = False


class SupervisorResponse(_Base):
    type: Literal[SignalType.SUPERVISOR_RESPONSE] = SignalType.SUPERVISOR_RESPONSE
    # solution_type drives handler dispatch; only direct_response + clarification_request are wired now.
    solution_type: Literal[
        "direct_response",
        "clarification_request",
        "skill_usage",
        "skill_build",
        "computer_use",
        "compound",
    ]
    spec: dict[str, Any] = Field(default_factory=dict)


# -- sub-agents ---------------------------------------------------------------------------------------


class SubagentSpawn(_Base):
    type: Literal[SignalType.SUBAGENT_SPAWN] = SignalType.SUBAGENT_SPAWN
    build_id: str
    subagent_id: str
    role: str = "subagent"
    instructions: str
    parent_task_id: str | None = None


class SubagentComplete(_Base):
    type: Literal[SignalType.SUBAGENT_COMPLETE] = SignalType.SUBAGENT_COMPLETE
    build_id: str
    subagent_id: str
    result: dict[str, Any] = Field(default_factory=dict)


class SubagentFailed(_Base):
    type: Literal[SignalType.SUBAGENT_FAILED] = SignalType.SUBAGENT_FAILED
    build_id: str
    subagent_id: str
    error: str


# -- verification gate --------------------------------------------------------------------------------


class VerificationPassed(_Base):
    type: Literal[SignalType.VERIFICATION_PASSED] = SignalType.VERIFICATION_PASSED
    build_id: str
    retries: int = 0
    notes: str | None = None


class VerificationFailed(_Base):
    type: Literal[SignalType.VERIFICATION_FAILED] = SignalType.VERIFICATION_FAILED
    build_id: str
    retries: int = 0
    diagnosis: str


# -- registry events ----------------------------------------------------------------------------------


class SkillRegistered(_Base):
    type: Literal[SignalType.SKILL_REGISTERED] = SignalType.SKILL_REGISTERED
    skill_name: str
    version: str


class PrimitiveRegistered(_Base):
    type: Literal[SignalType.PRIMITIVE_REGISTERED] = SignalType.PRIMITIVE_REGISTERED
    primitive_name: str


# -- compound / responses / control -------------------------------------------------------------------


class CompoundStep(_Base):
    type: Literal[SignalType.COMPOUND_STEP] = SignalType.COMPOUND_STEP
    chain_id: str
    index: int
    step_type: str
    spec: dict[str, Any] = Field(default_factory=dict)


class ClarificationRequest(_Base):
    type: Literal[SignalType.CLARIFICATION_REQUEST] = SignalType.CLARIFICATION_REQUEST
    questions: list[str]


class DirectResponse(_Base):
    type: Literal[SignalType.DIRECT_RESPONSE] = SignalType.DIRECT_RESPONSE
    text: str


class TimeoutSignal(_Base):
    type: Literal[SignalType.TIMEOUT] = SignalType.TIMEOUT
    where: str
    detail: str | None = None


# -- registry + validation ----------------------------------------------------------------------------

SIGNAL_MODELS: dict[SignalType, type[_Base]] = {
    SignalType.USER_MESSAGE: UserMessage,
    SignalType.ROUTER_RESPONSE: RouterResponse,
    SignalType.SUPERVISOR_RESPONSE: SupervisorResponse,
    SignalType.SUBAGENT_SPAWN: SubagentSpawn,
    SignalType.SUBAGENT_COMPLETE: SubagentComplete,
    SignalType.SUBAGENT_FAILED: SubagentFailed,
    SignalType.VERIFICATION_PASSED: VerificationPassed,
    SignalType.VERIFICATION_FAILED: VerificationFailed,
    SignalType.SKILL_REGISTERED: SkillRegistered,
    SignalType.PRIMITIVE_REGISTERED: PrimitiveRegistered,
    SignalType.COMPOUND_STEP: CompoundStep,
    SignalType.CLARIFICATION_REQUEST: ClarificationRequest,
    SignalType.DIRECT_RESPONSE: DirectResponse,
    SignalType.TIMEOUT: TimeoutSignal,
}

# A Signal is any of the concrete models.
Signal = _Base


class SchemaError(Exception):
    """Returned (not raised) by ``validate`` for malformed input, with an actionable hint."""

    def __init__(self, message: str, *, hint: str | None = None, signal_type: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.signal_type = signal_type

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"SchemaError(type={self.signal_type!r}, msg={self.message!r}, hint={self.hint!r})"


def validate(raw: dict[str, Any]) -> Signal | SchemaError:
    """Turn a raw dict into a typed Signal, or return a ``SchemaError`` with a schema hint.

    Never raises on bad input — callers (the service handler) bounce the SchemaError back to the source.
    """
    if not isinstance(raw, dict):
        return SchemaError(f"signal must be a dict, got {type(raw).__name__}")
    t = raw.get("type")
    if t is None:
        return SchemaError(
            "signal missing 'type'",
            hint=f"include 'type' as one of: {[s.value for s in SignalType]}",
        )
    try:
        st = SignalType(t)
    except ValueError:
        return SchemaError(
            f"unknown signal type {t!r}",
            hint=f"valid types: {[s.value for s in SignalType]}",
            signal_type=str(t),
        )
    model = SIGNAL_MODELS[st]
    try:
        return model.model_validate(raw)
    except ValidationError as e:
        return SchemaError(
            f"{model.__name__} validation failed: {e.errors(include_url=False)}",
            hint=f"expected schema: {model.model_json_schema()}",
            signal_type=st.value,
        )
