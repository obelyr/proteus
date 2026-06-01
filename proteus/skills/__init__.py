"""Skills loader + registry + semantic retrieval (on anthropics/skills)."""

from __future__ import annotations

from proteus.skills.embedder import AdapterEmbedder, Embedder
from proteus.skills.loader import (
    DisclosureLevel,
    LoadedSkill,
    ProteusMeta,
    SkillFormatError,
    SkillFrontmatter,
    SkillVersion,
    VerificationStatus,
    load_skill,
    render_skill_md,
    split_frontmatter,
    write_skill,
)
from proteus.skills.registry import DEFAULT_LIBRARY_DIR, SkillsLibrary
from proteus.skills.store import (
    ScoredSkill,
    SkillRow,
    SkillStore,
    SqliteVecStore,
)

__all__ = [
    "DEFAULT_LIBRARY_DIR",
    "AdapterEmbedder",
    "DisclosureLevel",
    "Embedder",
    "LoadedSkill",
    "ProteusMeta",
    "ScoredSkill",
    "SkillFormatError",
    "SkillFrontmatter",
    "SkillRow",
    "SkillStore",
    "SkillVersion",
    "SkillsLibrary",
    "SqliteVecStore",
    "VerificationStatus",
    "load_skill",
    "render_skill_md",
    "split_frontmatter",
    "write_skill",
]
