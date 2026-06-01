"""Skill format + loader — parse an Agent-Skills folder with progressive disclosure.

A Proteus skill is a folder that is **standard Agent-Skills compliant**: a ``SKILL.md`` with YAML
frontmatter (``name``, ``description``, optional ``license``) followed by a markdown instruction body,
plus optional sibling resources (``scripts/``, ``reference/``, ``templates/`` … any non-SKILL.md file or
dir). Proteus-specific bookkeeping (verification status, usage stats, version history) lives **outside**
the standard file, in a sidecar ``proteus.meta.yaml``, so the skill stays portable to any Agent-Skills host.

**Progressive disclosure** is the point of the loader:
  - **L1** — frontmatter only (``name`` + ``description``). Cheap; this is what the registry embeds/searches
    and what the router/supervisor sees first. ``load_skill(dir, level=1)`` never reads the body.
  - **L2** — the markdown instruction body, loaded on demand when a skill is actually selected.
  - **L3** — resource paths (scripts/templates/etc.), surfaced only when execution needs them.

Interop note: ``openhands.sdk.skills.Skill`` / ``load_skills_from_dir`` exist, but their model (3-tuple of
resource-keyed dicts, trigger semantics) doesn't match Proteus's sidecar + L1/L2/L3 needs, so we parse the
standard frontmatter ourselves (which we fully control) and keep SDK interop available for later.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

SKILL_FILE = "SKILL.md"
SIDECAR_FILE = "proteus.meta.yaml"


class DisclosureLevel(int, Enum):
    L1_DESCRIPTION = 1  # frontmatter only
    L2_BODY = 2  # + instruction body
    L3_RESOURCES = 3  # + resource paths


class SkillFrontmatter(BaseModel):
    """The standard, host-portable Agent-Skills frontmatter (kept spec-compliant)."""

    model_config = ConfigDict(extra="allow")
    name: str
    description: str
    license: str | None = None


class VerificationStatus(str, Enum):
    UNVERIFIED = "unverified"
    VERIFIED = "verified"
    FAILED = "failed"


class SkillVersion(BaseModel):
    """One entry in a skill's version history (promotion is gated at F5)."""

    model_config = ConfigDict(extra="forbid")
    version: int
    gate_score: float | None = None
    note: str = ""


class ProteusMeta(BaseModel):
    """Sidecar (``proteus.meta.yaml``) — Proteus bookkeeping kept out of the portable SKILL.md."""

    model_config = ConfigDict(extra="forbid")
    verification: VerificationStatus = VerificationStatus.UNVERIFIED
    usage_count: int = 0
    failure_count: int = 0
    version: int = 1
    version_history: list[SkillVersion] = Field(default_factory=list)
    embed_model: str | None = None
    embed_dim: int | None = None

    @property
    def failure_rate(self) -> float:
        total = self.usage_count + self.failure_count
        return self.failure_count / total if total else 0.0


class LoadedSkill(BaseModel):
    """A skill loaded to some disclosure level. ``body``/``resources`` are None until their level."""

    model_config = ConfigDict(extra="forbid")
    path: Path
    frontmatter: SkillFrontmatter
    meta: ProteusMeta
    level: DisclosureLevel
    body: str | None = None
    resources: list[Path] | None = None

    @property
    def name(self) -> str:
        return self.frontmatter.name

    @property
    def description(self) -> str:
        return self.frontmatter.description


class SkillFormatError(ValueError):
    """Raised when a skill folder / SKILL.md is malformed."""


# -- parsing ------------------------------------------------------------------------------------------
def split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Split a SKILL.md into (frontmatter dict, body). Requires a leading ``---`` YAML block."""
    if not text.startswith("---"):
        raise SkillFormatError("SKILL.md must start with a YAML frontmatter block (`---`)")
    parts = text.split("---", 2)
    if len(parts) < 3:
        raise SkillFormatError("unterminated frontmatter block in SKILL.md")
    try:
        data = yaml.safe_load(parts[1]) or {}
    except yaml.YAMLError as e:
        raise SkillFormatError(f"invalid YAML frontmatter: {e}") from e
    if not isinstance(data, dict):
        raise SkillFormatError("frontmatter must be a mapping")
    return data, parts[2].lstrip("\n")


def _discover_resources(skill_dir: Path) -> list[Path]:
    """All files/dirs in the skill folder except SKILL.md and the sidecar (L3 resources)."""
    skip = {SKILL_FILE, SIDECAR_FILE}
    return sorted(p for p in skill_dir.iterdir() if p.name not in skip)


def load_meta(skill_dir: Path) -> ProteusMeta:
    """Load the sidecar if present, else a default (unverified) meta."""
    sidecar = skill_dir / SIDECAR_FILE
    if not sidecar.is_file():
        return ProteusMeta()
    data = yaml.safe_load(sidecar.read_text(encoding="utf-8")) or {}
    return ProteusMeta.model_validate(data)


def load_skill(
    skill_dir: Path | str,
    level: DisclosureLevel | int = DisclosureLevel.L2_BODY,
) -> LoadedSkill:
    """Load a skill folder to the requested disclosure level.

    L1 reads frontmatter only (body is **not** read); L2 adds the body; L3 adds resource paths.
    """
    skill_dir = Path(skill_dir)
    level = DisclosureLevel(int(level))
    skill_file = skill_dir / SKILL_FILE
    if not skill_file.is_file():
        raise SkillFormatError(f"no {SKILL_FILE} in {skill_dir}")

    text = skill_file.read_text(encoding="utf-8")
    fm_data, body = split_frontmatter(text)
    frontmatter = SkillFrontmatter.model_validate(fm_data)
    meta = load_meta(skill_dir)

    loaded = LoadedSkill(
        path=skill_dir,
        frontmatter=frontmatter,
        meta=meta,
        level=level,
    )
    if level >= DisclosureLevel.L2_BODY:
        loaded.body = body
    if level >= DisclosureLevel.L3_RESOURCES:
        loaded.resources = _discover_resources(skill_dir)
    return loaded


# -- writing ------------------------------------------------------------------------------------------
def render_skill_md(frontmatter: SkillFrontmatter, body: str) -> str:
    """Render a standard, spec-compliant SKILL.md string from frontmatter + body."""
    fm = {"name": frontmatter.name, "description": frontmatter.description}
    if frontmatter.license:
        fm["license"] = frontmatter.license
    fm_yaml = yaml.safe_dump(fm, sort_keys=False, allow_unicode=True).strip()
    return f"---\n{fm_yaml}\n---\n\n{body.strip()}\n"


def write_skill(
    skill_dir: Path | str,
    frontmatter: SkillFrontmatter,
    body: str,
    meta: ProteusMeta | None = None,
) -> Path:
    """Write a skill folder: ``SKILL.md`` (standard) + ``proteus.meta.yaml`` (sidecar). Returns the dir."""
    skill_dir = Path(skill_dir)
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / SKILL_FILE).write_text(render_skill_md(frontmatter, body), encoding="utf-8")
    meta = meta or ProteusMeta()
    (skill_dir / SIDECAR_FILE).write_text(
        yaml.safe_dump(meta.model_dump(mode="json"), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return skill_dir
