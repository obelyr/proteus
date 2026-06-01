"""Primitive interfaces + usage/build spec templates.

A *primitive* is a built-in capability available to agents: Tools, MCP connectors, Memory, Planning, Eval,
CUA. All primitives are discovered via the registry (never hard-imported by callers — modularity rule).
"""

from __future__ import annotations

import abc
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class PrimitiveKind(str, Enum):
    TOOL = "tool"
    CONNECTOR = "connector"  # MCP
    MEMORY = "memory"
    PLANNING = "planning"
    EVAL = "eval"
    CUA = "cua"


class PrimitiveUsageSpec(BaseModel):
    """How a caller asks to use a primitive."""

    model_config = ConfigDict(extra="forbid")
    primitive_name: str
    inputs: dict[str, Any] = Field(default_factory=dict)


class PrimitiveBuildSpec(BaseModel):
    """How a builder sub-agent is asked to construct a new primitive (used at Milestone D)."""

    model_config = ConfigDict(extra="forbid")
    name: str
    kind: PrimitiveKind
    description: str
    requirements: list[str] = Field(default_factory=list)
    success_criteria: list[str] = Field(default_factory=list)


class Primitive(abc.ABC):
    """Base class for all primitives. Subclasses set ``name``/``kind`` and implement ``describe``."""

    name: str
    kind: PrimitiveKind

    @abc.abstractmethod
    def describe(self) -> str:
        """One-line, third-person description (used for routing + supervisor context)."""

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return f"<Primitive {self.kind.value}:{self.name}>"
