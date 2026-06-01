"""Primitive registry + base interfaces."""

from proteus.primitives.base import (
    Primitive,
    PrimitiveBuildSpec,
    PrimitiveKind,
    PrimitiveUsageSpec,
)
from proteus.primitives.registry import PrimitiveRegistry, default_registry
from proteus.primitives.resolver import (
    CapabilityResolver,
    Resolution,
    ResolutionTier,
    TIER_ORDER,
    skill_probe_from_library,
)

__all__ = [
    "Primitive",
    "PrimitiveKind",
    "PrimitiveUsageSpec",
    "PrimitiveBuildSpec",
    "PrimitiveRegistry",
    "default_registry",
    "CapabilityResolver",
    "Resolution",
    "ResolutionTier",
    "TIER_ORDER",
    "skill_probe_from_library",
]
