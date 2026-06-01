"""TraceExporter: OpenHands EventLog subscriber -> JSONL traces (THE SEAM).

PROTECTED: the harness may NOT self-edit this package.
"""

from proteus.trace.exporter import (
    DEFAULT_TRACE_DIR,
    TraceCollector,
    read_traces,
)
from proteus.trace.record import (
    TRACE_SCHEMA_VERSION,
    ActionRec,
    Decision,
    DecisionKind,
    ErrorRec,
    ObservationRec,
    Outcome,
    Reward,
    RewardComponents,
    Timing,
    TraceRecord,
)

__all__ = [
    "TraceCollector",
    "read_traces",
    "DEFAULT_TRACE_DIR",
    "TraceRecord",
    "TRACE_SCHEMA_VERSION",
    "Decision",
    "DecisionKind",
    "ActionRec",
    "ObservationRec",
    "Reward",
    "RewardComponents",
    "Timing",
    "ErrorRec",
    "Outcome",
]
