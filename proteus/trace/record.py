"""TraceRecord schema — the data contract of THE SEAM.

PROTECTED. One ``TraceRecord`` per task. It is what the outer loop (Milestone F) consumes, so it must be
complete (all decisions), attributable (``harness_version`` + ``parent_task_id`` trees), and reward-bearing.
See the build plan's "THE SEAM" section. ``trace_schema_version`` is bumped only with a migration.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

TRACE_SCHEMA_VERSION = "1.0.0"


class Outcome(str, Enum):
    SUCCESS = "success"
    FAILED = "failed"
    ESCALATED = "escalated"
    ABORTED = "aborted"
    PENDING = "pending"


class DecisionKind(str, Enum):
    """Proteus-level decisions — NOT native OpenHands events; the handler must emit these (seam gap)."""

    ROUTER = "router"
    SUPERVISOR = "supervisor"
    RESOLUTION_TIER = "resolution_tier"
    SUBAGENT_SPAWN = "subagent_spawn"


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: DecisionKind
    detail: dict[str, Any] = Field(default_factory=dict)
    step: int = 0


class ActionRec(BaseModel):
    """A tool / MCP / skill invocation (normalized from OpenHands ActionEvent)."""

    model_config = ConfigDict(extra="forbid")
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    step: int = 0


class ObservationRec(BaseModel):
    """Result of an action (normalized from OpenHands ObservationEvent)."""

    model_config = ConfigDict(extra="forbid")
    summary: str
    step: int = 0


class RewardComponents(BaseModel):
    """The breakdown behind the scalar reward (retained for the optimizer). All in [0,1] unless noted."""

    model_config = ConfigDict(extra="forbid")
    verification: float | None = None
    outcome: float | None = None
    skill_efficacy: float | None = None
    efficiency: float | None = None
    feedback: float | None = None


class Reward(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scalar: float
    components: RewardComponents = Field(default_factory=RewardComponents)


class Timing(BaseModel):
    model_config = ConfigDict(extra="forbid")
    started_at: float | None = None
    ended_at: float | None = None
    latency_s: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost_usd: float | None = None
    resolution_tier: str | None = None


class ErrorRec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    where: str
    message: str
    step: int = 0


class TraceRecord(BaseModel):
    """One task's full, attributable trajectory + reward. Append-only & idempotent (see exporter)."""

    model_config = ConfigDict(extra="forbid")

    trace_schema_version: str = TRACE_SCHEMA_VERSION
    task_id: str
    parent_task_id: str | None = None
    session_id: str | None = None

    # Attribution: the editable-config version this task ran under (frozen at task start).
    harness_version: str

    # Input: the classified message + a digest of the assembled payload (NOT a full dump).
    input: dict[str, Any] = Field(default_factory=dict)

    decisions: list[Decision] = Field(default_factory=list)
    actions: list[ActionRec] = Field(default_factory=list)
    observations: list[ObservationRec] = Field(default_factory=list)

    outcome: Outcome = Outcome.PENDING
    response_digest: str | None = None

    reward: Reward | None = None  # null until the gate computes it
    timing: Timing = Field(default_factory=Timing)
    errors: list[ErrorRec] = Field(default_factory=list)
