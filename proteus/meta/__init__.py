"""Super-supervisor (outer loop) wiring + gated apply-step.

PROTECTED: the harness may NOT self-edit this package."""

from __future__ import annotations

from proteus.meta.apply import (
    PROTECTED_PACKAGES,
    ApplyResult,
    ApplyStepError,
    ConfigApplyStep,
    EditProposal,
)
from proteus.meta.loop import DemoResult, SelfImprovementLoop, hash_dir
from proteus.meta.trace_adapter import candidate_score, export_traces

__all__ = [
    "PROTECTED_PACKAGES",
    "ApplyResult",
    "ApplyStepError",
    "ConfigApplyStep",
    "DemoResult",
    "EditProposal",
    "SelfImprovementLoop",
    "candidate_score",
    "export_traces",
    "hash_dir",
]
