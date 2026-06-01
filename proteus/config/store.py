"""Versioned, self-editable config store + ``harness_version``.

The **editable config set** (``proteus/config/editable/``) is the surface the outer loop (Milestone F)
is allowed to mutate: prompt templates, model routing, and reward weights. Every trace is tagged with
``harness_version()`` — a content hash over that set — so the optimizer can attribute improvements to a
specific configuration. Everything OUTSIDE this directory (handler, signals, trace, verify, meta
apply-step) is PROTECTED and never contributes to the version / is never edited by the loop.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from proteus.llm import RoleConfig

# The single editable directory. The apply-step's allowlist (F3) is exactly this subtree.
EDITABLE_DIR = Path(__file__).parent / "editable"
PROMPTS_DIR = EDITABLE_DIR / "prompts"


class ConfigError(RuntimeError):
    """Raised on missing/malformed config."""


def _editable_files() -> list[Path]:
    """All files in the editable set, sorted by relative path (stable ordering for hashing)."""
    if not EDITABLE_DIR.is_dir():
        raise ConfigError(f"editable config dir missing: {EDITABLE_DIR}")
    return sorted(
        (p for p in EDITABLE_DIR.rglob("*") if p.is_file() and not p.name.startswith(".")),
        key=lambda p: p.relative_to(EDITABLE_DIR).as_posix(),
    )


def harness_version() -> str:
    """Content hash over the editable config set.

    Deterministic: depends only on file contents + relative paths, not mtimes. Changing any prompt,
    model route, or reward weight changes this value; reverting restores it. Format: ``sha256:<12 hex>``.
    """
    h = hashlib.sha256()
    for path in _editable_files():
        rel = path.relative_to(EDITABLE_DIR).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return f"sha256:{h.hexdigest()[:12]}"


def get_prompt(name: str) -> str:
    """Return the text of an editable prompt template (``name`` without the ``.md`` suffix)."""
    path = PROMPTS_DIR / f"{name}.md"
    if not path.is_file():
        raise ConfigError(f"prompt not found: {path}")
    return path.read_text(encoding="utf-8")


def _load_yaml(name: str) -> dict[str, Any]:
    path = EDITABLE_DIR / name
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError(f"config {name} must be a mapping, got {type(data).__name__}")
    return data


def role_configs() -> dict[str, RoleConfig]:
    """Build the per-role model map (feeds ``LLMAdapter``) from ``models.yaml``."""
    raw = _load_yaml("models.yaml").get("roles", {})
    if not raw:
        raise ConfigError("models.yaml has no 'roles' mapping")
    out: dict[str, RoleConfig] = {}
    for role, cfg in raw.items():
        if "model" not in cfg:
            raise ConfigError(f"role {role!r} missing 'model'")
        out[role] = RoleConfig(
            model=cfg["model"],
            base_url=cfg.get("base_url"),
            api_key=cfg.get("api_key"),
            native_tool_calling=cfg.get("native_tool_calling", False),
            temperature=cfg.get("temperature"),
            timeout=cfg.get("timeout"),
            max_output_tokens=cfg.get("max_output_tokens"),
            extra=cfg.get("extra", {}) or {},
        )
    return out


def get_model(role: str) -> RoleConfig:
    """Return the :class:`RoleConfig` for one role."""
    cfgs = role_configs()
    if role not in cfgs:
        raise ConfigError(f"unknown role {role!r}; known: {sorted(cfgs)}")
    return cfgs[role]


def reward_weights() -> dict[str, Any]:
    """Return the editable reward weights (used by the gate/seam)."""
    return _load_yaml("reward_weights.yaml")


@lru_cache(maxsize=1)
def load() -> "Config":
    """Convenience accessor bundling the whole editable config (cached snapshot)."""
    return Config(
        version=harness_version(),
        roles=role_configs(),
        reward_weights=reward_weights(),
    )


def reload() -> "Config":
    """Invalidate the cached :func:`load` snapshot and return a fresh one.

    The self-improvement loop (Milestone F) edits files in the editable set on disk; call this after an
    apply-step so the cached ``Config`` snapshot reflects the new content (and the new ``harness_version``).
    Note: ``get_prompt``/``harness_version``/``role_configs``/``reward_weights`` already read fresh from
    disk every call — only the bundled ``load()`` snapshot is cached — so this primarily refreshes callers
    that hold onto a ``Config`` via ``load()``.
    """
    load.cache_clear()
    return load()


class Config:
    """Immutable snapshot of the editable config at a point in time."""

    def __init__(
        self,
        version: str,
        roles: dict[str, RoleConfig],
        reward_weights: dict[str, Any],
    ) -> None:
        self.version = version
        self.roles = roles
        self.reward_weights = reward_weights

    def get_prompt(self, name: str) -> str:
        return get_prompt(name)

    def get_model(self, role: str) -> RoleConfig:
        return self.roles[role]
