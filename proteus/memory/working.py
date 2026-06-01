"""Short-term scratch store — a tiny keyed buffer for in-flight task working memory.

This is the *short-term* half of Proteus memory (the long-term half is the skills library). It holds
small, structured scratch values while a task — or a compound multi-step plan — is in flight, keyed by an
arbitrary scope id (e.g. a build id). Milestone D5 builds sub-agent result accumulation on top of this
same store; here we provide just the buffer + namespacing so that work has a home.

Deliberately in-memory and dependency-free: working memory is ephemeral by definition, and durable history
already lives in the OpenHands EventLog + the trace seam.
"""

from __future__ import annotations

from typing import Any


class ScratchStore:
    """A namespaced, in-memory key/value scratch buffer for working memory.

    Values are grouped under a ``scope`` (e.g. a task or build id) so concurrent tasks don't collide and a
    whole scope can be cleared at once when its task finishes.
    """

    def __init__(self) -> None:
        self._scopes: dict[str, dict[str, Any]] = {}

    def put(self, scope: str, key: str, value: Any) -> None:
        self._scopes.setdefault(scope, {})[key] = value

    def get(self, scope: str, key: str, default: Any = None) -> Any:
        return self._scopes.get(scope, {}).get(key, default)

    def has(self, scope: str, key: str) -> bool:
        return key in self._scopes.get(scope, {})

    def items(self, scope: str) -> dict[str, Any]:
        """Return a copy of the whole scope's contents (empty dict if the scope is unknown)."""
        return dict(self._scopes.get(scope, {}))

    def append(self, scope: str, key: str, value: Any) -> list[Any]:
        """Append to a list-valued scratch slot, creating it if absent. Returns the updated list."""
        bucket = self._scopes.setdefault(scope, {})
        lst = bucket.get(key)
        if not isinstance(lst, list):
            lst = []
            bucket[key] = lst
        lst.append(value)
        return lst

    def clear(self, scope: str) -> None:
        """Drop everything stored under a scope (call when its task completes)."""
        self._scopes.pop(scope, None)

    def scopes(self) -> list[str]:
        return list(self._scopes)
