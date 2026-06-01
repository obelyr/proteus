"""Skills library — versioned, semantically-searchable registry of reusable skills.

Ties D1 (the loader/format) to D2 (hybrid retrieval). ``register`` writes a standard skill folder + sidecar
(via the loader), embeds its **description** (never its code), and upserts it into the store. ``search``
runs hybrid semantic+keyword retrieval (RRF, in the store). ``get`` loads a skill back from disk to a
chosen disclosure level. ``update_verification`` records gate outcomes into the sidecar (used by D6/F5).

Everything pluggable is behind an interface: the vector/keyword backend is a ``SkillStore`` (default
``SqliteVecStore``) and the embedding backend is an ``Embedder`` (default ``AdapterEmbedder`` over the
Proteus LLM adapter). The embed model + dim are recorded in each skill's sidecar so the library can detect
a model change and re-embed.
"""

from __future__ import annotations

from pathlib import Path

from proteus.skills.embedder import Embedder
from proteus.skills.loader import (
    DisclosureLevel,
    LoadedSkill,
    ProteusMeta,
    SkillFrontmatter,
    VerificationStatus,
    load_skill,
    write_skill,
)
from proteus.skills.store import ScoredSkill, SkillRow, SkillStore, SqliteVecStore

DEFAULT_LIBRARY_DIR = Path("skills")


class SkillsLibrary:
    """A directory of skill folders plus a hybrid (vector+keyword) index over their descriptions."""

    def __init__(
        self,
        embedder: Embedder,
        *,
        library_dir: Path | str = DEFAULT_LIBRARY_DIR,
        store: SkillStore | None = None,
        db_path: Path | str = ":memory:",
    ) -> None:
        self._embedder = embedder
        self._dir = Path(library_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._store = store or SqliteVecStore(db_path, dim=embedder.dim)

    # -- registration -----------------------------------------------------------------------------
    def register(
        self,
        frontmatter: SkillFrontmatter,
        body: str,
        *,
        meta: ProteusMeta | None = None,
    ) -> LoadedSkill:
        """Write the skill folder + sidecar, embed its description, and index it. Returns the loaded skill."""
        meta = meta or ProteusMeta()
        meta.embed_model = self._embedder.name
        meta.embed_dim = self._embedder.dim
        skill_dir = self._dir / frontmatter.name
        write_skill(skill_dir, frontmatter, body, meta)

        embedding = self._embedder.embed([frontmatter.description])[0]
        self._store.upsert(
            SkillRow(
                name=frontmatter.name,
                description=frontmatter.description,
                path=str(skill_dir),
            ),
            embedding,
        )
        return load_skill(skill_dir, level=DisclosureLevel.L2_BODY)

    def register_existing(self, skill_dir: Path | str) -> LoadedSkill:
        """Index an already-written skill folder (embeds its description, records embed model/dim)."""
        loaded = load_skill(skill_dir, level=DisclosureLevel.L1_DESCRIPTION)
        loaded.meta.embed_model = self._embedder.name
        loaded.meta.embed_dim = self._embedder.dim
        write_skill(loaded.path, loaded.frontmatter, _read_body(loaded.path), loaded.meta)

        embedding = self._embedder.embed([loaded.description])[0]
        self._store.upsert(
            SkillRow(name=loaded.name, description=loaded.description, path=str(loaded.path)),
            embedding,
        )
        return loaded

    # -- retrieval --------------------------------------------------------------------------------
    def search(self, query: str, k: int = 5) -> list[ScoredSkill]:
        """Hybrid semantic + keyword search over skill descriptions (RRF-fused)."""
        query_embedding = self._embedder.embed([query])[0]
        return self._store.search(query_embedding, query, k)

    def get(
        self,
        name: str,
        level: DisclosureLevel | int = DisclosureLevel.L2_BODY,
    ) -> LoadedSkill | None:
        """Load a registered skill from disk to the requested disclosure level."""
        row = self._store.get(name)
        if row is None:
            return None
        return load_skill(row.path, level=level)

    def names(self) -> list[str]:
        return self._store.names()

    # -- verification + stats (sidecar) -----------------------------------------------------------
    def update_verification(
        self,
        name: str,
        status: VerificationStatus,
        *,
        gate_score: float | None = None,
    ) -> LoadedSkill:
        """Record a gate outcome into the skill's sidecar (used by the D6 gate and F5 promotion)."""
        skill = self.get(name, level=DisclosureLevel.L2_BODY)
        if skill is None:
            raise KeyError(f"skill not found: {name!r}")
        skill.meta.verification = status
        if gate_score is not None and skill.meta.version_history:
            skill.meta.version_history[-1].gate_score = gate_score
        write_skill(skill.path, skill.frontmatter, skill.body or "", skill.meta)
        return skill

    def record_usage(self, name: str, *, success: bool) -> None:
        """Bump usage/failure counts in the sidecar (D3 skill-usage path increments this)."""
        skill = self.get(name, level=DisclosureLevel.L2_BODY)
        if skill is None:
            raise KeyError(f"skill not found: {name!r}")
        if success:
            skill.meta.usage_count += 1
        else:
            skill.meta.failure_count += 1
        write_skill(skill.path, skill.frontmatter, skill.body or "", skill.meta)


def _read_body(skill_dir: Path) -> str:
    loaded = load_skill(skill_dir, level=DisclosureLevel.L2_BODY)
    return loaded.body or ""
