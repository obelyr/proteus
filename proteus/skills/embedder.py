"""Embedder interface for the skills library — decouples retrieval from any one embedding backend.

The skills registry embeds **skill descriptions** (never code) for semantic search. It depends only on this
small ``Embedder`` protocol so the backend is swappable (modularity rule): the default wraps the Proteus
``LLMAdapter`` (Ollama ``nomic-embed-text`` or OpenAI), and tests use a deterministic fake so retrieval
logic is verifiable without a live model.

Each embedder reports a stable ``name`` and ``dim`` so the registry can record ``embed_model``/``embed_dim``
in each skill's sidecar and re-embed when the model changes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from proteus.llm import LLMAdapter


@runtime_checkable
class Embedder(Protocol):
    """Anything that can turn texts into fixed-dimension vectors."""

    @property
    def name(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class AdapterEmbedder:
    """Default embedder: delegates to the Proteus ``LLMAdapter`` embedding role (Ollama/OpenAI)."""

    def __init__(self, adapter: LLMAdapter, *, role: str = "embedding") -> None:
        self._adapter = adapter
        self._role = role
        self._dim: int | None = None

    @property
    def name(self) -> str:
        return self._adapter.config_for(self._role).model

    @property
    def dim(self) -> int:
        if self._dim is None:
            # Discover dimensionality once, lazily, from a probe embedding.
            self._dim = len(self._adapter.embed(["dimension probe"], role=self._role)[0])
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._adapter.embed(texts, role=self._role)
