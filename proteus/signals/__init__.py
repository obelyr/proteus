"""Typed signal protocol (Pydantic) for all cross-module messages.

PROTECTED: the harness may NOT self-edit this package.
"""

from proteus.signals.protocol import (
    SIGNAL_MODELS,
    ClarificationRequest,
    CompoundStep,
    DirectResponse,
    PrimitiveRegistered,
    RouterResponse,
    SchemaError,
    Signal,
    SignalType,
    SkillRegistered,
    SubagentComplete,
    SubagentFailed,
    SubagentSpawn,
    SupervisorResponse,
    TimeoutSignal,
    UserMessage,
    VerificationFailed,
    VerificationPassed,
    validate,
)

__all__ = [
    "SignalType",
    "Signal",
    "SchemaError",
    "validate",
    "SIGNAL_MODELS",
    "UserMessage",
    "RouterResponse",
    "SupervisorResponse",
    "SubagentSpawn",
    "SubagentComplete",
    "SubagentFailed",
    "VerificationPassed",
    "VerificationFailed",
    "SkillRegistered",
    "PrimitiveRegistered",
    "CompoundStep",
    "ClarificationRequest",
    "DirectResponse",
    "TimeoutSignal",
]
