"""Primitive registry — uniform discovery/registration for all primitives.

Callers (router, supervisor, sub-agents) find primitives here by name/kind; they never import primitive
classes directly. A process-wide default registry is provided, plus a class for isolated instances (tests,
sub-agents with scoped capability sets).
"""

from __future__ import annotations

from proteus.primitives.base import Primitive, PrimitiveKind


class PrimitiveRegistry:
    def __init__(self) -> None:
        self._by_name: dict[str, Primitive] = {}

    def register(self, primitive: Primitive) -> None:
        if not getattr(primitive, "name", None):
            raise ValueError("primitive must have a non-empty name")
        self._by_name[primitive.name] = primitive

    def exists(self, name: str | None) -> bool:
        return bool(name) and name in self._by_name

    def get(self, name: str) -> Primitive:
        if name not in self._by_name:
            raise KeyError(f"primitive not found: {name!r}")
        return self._by_name[name]

    def list(self, kind: PrimitiveKind | None = None) -> list[Primitive]:
        items = list(self._by_name.values())
        if kind is not None:
            items = [p for p in items if p.kind == kind]
        return items

    def names(self, kind: PrimitiveKind | None = None) -> list[str]:
        return [p.name for p in self.list(kind)]

    def describe_all(self) -> list[str]:
        return [f"{p.name} ({p.kind.value}): {p.describe()}" for p in self.list()]


# Process-wide default registry. Tests/sub-agents may create their own PrimitiveRegistry().
_DEFAULT = PrimitiveRegistry()


def default_registry() -> PrimitiveRegistry:
    return _DEFAULT
