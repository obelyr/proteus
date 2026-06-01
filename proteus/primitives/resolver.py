"""Capability resolution chain — pick the cheapest tier that can satisfy a request.

When the harness must satisfy a capability need, it should prefer the cheapest, most-reused option and only
fall back to more expensive ones. D8 encodes that order as an explicit chain:

    existing skill  ≫  MCP connector  ≫  tool  ≫  build (author a new skill)  ≫  CUA

``CapabilityResolver.resolve`` walks the tiers in order and returns the FIRST that reports it can handle the
request, along with the resolving tier — which is logged as the trace's resolution tier (a reward/efficiency
component: a skill-solvable task that reaches ``build`` is a worse, costlier resolution than one resolved by
an existing skill). ``build`` is the always-available fallback before CUA: if nothing reusable exists, the
harness builds a new skill (D7); ``cua`` is the terminal fallback.

Each tier is a small, injectable probe (modularity rule) so the chain is testable without live models and so
backends can be swapped. The resolver decides *which tier*; the caller dispatches to the matching subsystem.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from proteus.skills.registry import SkillsLibrary


class ResolutionTier(str, Enum):
    SKILL = "skill"
    MCP = "mcp"
    TOOL = "tool"
    BUILD = "build"
    CUA = "cua"


# The fixed preference order (cheap/reused → expensive). build is the fallback before the terminal CUA.
TIER_ORDER: tuple[ResolutionTier, ...] = (
    ResolutionTier.SKILL,
    ResolutionTier.MCP,
    ResolutionTier.TOOL,
    ResolutionTier.BUILD,
    ResolutionTier.CUA,
)


@dataclass
class Resolution:
    """Which tier resolved a request, and the identifier of the matching capability (if any)."""

    tier: ResolutionTier
    capability: str | None = None


# A probe answers "can this tier satisfy the request?" → the capability id it would use, or None.
TierProbe = Callable[[str], str | None]


class CapabilityResolver:
    """Walks the tiers in fixed order; returns the first that can satisfy the request."""

    def __init__(
        self,
        *,
        skill_probe: TierProbe | None = None,
        mcp_probe: TierProbe | None = None,
        tool_probe: TierProbe | None = None,
        cua_available: bool = True,
    ) -> None:
        self._probes: dict[ResolutionTier, TierProbe] = {
            ResolutionTier.SKILL: skill_probe or _never,
            ResolutionTier.MCP: mcp_probe or _never,
            ResolutionTier.TOOL: tool_probe or _never,
        }
        self._cua_available = cua_available

    def resolve(self, request: str) -> Resolution:
        """Return the first tier (in order) that can satisfy ``request``.

        skill/mcp/tool consult their probes; ``build`` is always available (author a new skill) and is
        therefore the resolution whenever nothing reusable matched — *unless* CUA is the only thing left
        and build is disabled, which never happens here (build precedes CUA and is always on).
        """
        for tier in (ResolutionTier.SKILL, ResolutionTier.MCP, ResolutionTier.TOOL):
            cap = self._probes[tier](request)
            if cap is not None:
                return Resolution(tier=tier, capability=cap)
        # Nothing reusable matched → build a new skill (the self-building fallback, D7).
        return Resolution(tier=ResolutionTier.BUILD, capability=None)

    @staticmethod
    def order() -> tuple[ResolutionTier, ...]:
        return TIER_ORDER


def _never(_request: str) -> str | None:
    return None


def skill_probe_from_library(library: SkillsLibrary, *, min_results: int = 1) -> TierProbe:
    """A skill-tier probe backed by the skills library: resolves if a search returns a match."""

    def _probe(request: str) -> str | None:
        try:
            hits = library.search(request, k=1)
        except Exception:  # noqa: BLE001 - a retrieval failure just means "skill tier can't resolve"
            return None
        return hits[0].name if len(hits) >= min_results else None

    return _probe
