"""Gated apply-step — the ONLY way the outer loop's proposed edits reach disk. PROTECTED.

The self-improvement loop proposes edits to improve the harness. This module is the gate those edits must
pass. Its guarantees, in order:

  1. **Allowlist** — an edit may only touch a file inside the editable config set (``proteus/config/editable``).
     Any path that resolves outside it — a PROTECTED package (service_handler/signals/trace/verify/meta),
     anywhere else in the repo, or via ``..``/symlink traversal — is **refused**. This is the hard boundary
     that keeps the harness from self-editing its own core.
  2. **Approval** — even an allowed edit is only written when explicitly approved (human-in-the-loop
     initially). ``dry_run`` previews without writing; ``apply`` requires ``approved=True``.
  3. **Versioned** — a successful apply changes ``harness_version()`` (content hash over the editable set)
     and invalidates the config cache, so the next task runs under — and is traced with — the new version.

PROTECTED: the harness may not self-edit this package (it would otherwise be able to widen its own allowlist).
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict

from proteus.config import EDITABLE_DIR, harness_version, reload

# The PROTECTED packages, named explicitly for clear rejection messages (the real guard is the allowlist:
# anything not under EDITABLE_DIR is refused, so this list is documentation + better diagnostics).
PROTECTED_PACKAGES = (
    "proteus/service_handler",
    "proteus/signals",
    "proteus/trace",
    "proteus/verify",
    "proteus/meta",
)


class EditProposal(BaseModel):
    """One proposed edit to a single editable-config file (path relative to the repo or absolute)."""

    model_config = ConfigDict(extra="forbid")
    path: str
    new_content: str
    rationale: str = ""


class ApplyResult(BaseModel):
    """Outcome of a dry-run or apply."""

    model_config = ConfigDict(extra="forbid")
    allowed: bool
    applied: bool = False
    reason: str = ""
    resolved_path: str | None = None
    old_version: str | None = None
    new_version: str | None = None


class ApplyStepError(RuntimeError):
    """Raised only for programmer misuse (e.g. applying an un-vetted proposal); policy rejections are
    returned as ``ApplyResult(allowed=False)``, never raised."""


class ConfigApplyStep:
    """Validates + applies edits to the editable config set, enforcing the PROTECTED allowlist."""

    def __init__(self, editable_dir: Path | str = EDITABLE_DIR) -> None:
        # Resolve the allowlist root once; all proposals must resolve to a descendant of it.
        self._root = Path(editable_dir).resolve()

    # -- allowlist ---------------------------------------------------------------------------------
    def _vet(self, proposal: EditProposal) -> tuple[bool, str, Path | None]:
        """Return (allowed, reason, resolved_path). Refuses anything outside the editable root.

        Containment is decided AFTER resolving, so ``..``/symlink escapes are caught. Crucially, a
        repo-relative path that names a ``proteus/<pkg>`` package (i.e. mentions a source package, not the
        ``config/editable`` set) is refused outright — it must never be re-based under the editable root and
        thereby smuggled into the allowlist.
        """
        normalized = proposal.path.replace("\\", "/")

        # Explicit refusal: any path that references a proteus source package other than the editable set.
        for pkg in PROTECTED_PACKAGES:
            if pkg in normalized:
                return False, f"refused: {pkg} is PROTECTED and not editable", None
        if "proteus/" in normalized and "config/editable" not in normalized:
            return False, "refused: path references a proteus source package, not the editable set", None

        raw = Path(proposal.path)
        candidate = (raw if raw.is_absolute() else (self._root / _strip_repo_prefix(raw))).resolve()

        if not _is_within(candidate, self._root):
            return False, "refused: path is outside the editable config set", candidate

        # Must be an existing file in the set, or a new file directly under it (not a directory).
        if candidate.exists() and candidate.is_dir():
            return False, "refused: target is a directory", candidate
        return True, "", candidate

    def dry_run(self, proposal: EditProposal) -> ApplyResult:
        """Validate the proposal and preview the version change WITHOUT writing anything."""
        allowed, reason, candidate = self._vet(proposal)
        if not allowed:
            return ApplyResult(allowed=False, reason=reason, resolved_path=str(candidate) if candidate else None)
        return ApplyResult(
            allowed=True,
            applied=False,
            reason="dry-run OK; edit is within the editable set",
            resolved_path=str(candidate),
            old_version=harness_version(),
            new_version="(unchanged until applied)",
        )

    def apply(self, proposal: EditProposal, *, approved: bool) -> ApplyResult:
        """Write the edit IF it is allowed AND approved. Bumps harness_version + reloads config."""
        allowed, reason, candidate = self._vet(proposal)
        if not allowed:
            return ApplyResult(allowed=False, reason=reason, resolved_path=str(candidate) if candidate else None)
        if not approved:
            return ApplyResult(
                allowed=True,
                applied=False,
                reason="allowed but not approved; apply requires approved=True",
                resolved_path=str(candidate),
                old_version=harness_version(),
            )

        assert candidate is not None
        old_version = harness_version()
        candidate.parent.mkdir(parents=True, exist_ok=True)
        candidate.write_text(proposal.new_content, encoding="utf-8")
        reload()  # invalidate the cached config snapshot so the next run sees the edit
        new_version = harness_version()
        return ApplyResult(
            allowed=True,
            applied=True,
            reason="applied",
            resolved_path=str(candidate),
            old_version=old_version,
            new_version=new_version,
        )


def _strip_repo_prefix(rel: Path) -> Path:
    """Map a repo-relative path like ``proteus/config/editable/prompts/router.md`` to its tail under the
    editable root, so callers can pass either a full repo-relative path or one relative to the set."""
    parts = rel.as_posix()
    marker = "config/editable/"
    if marker in parts:
        return Path(parts.split(marker, 1)[1])
    return rel


def _is_within(candidate: Path, root: Path) -> bool:
    """True iff ``candidate`` is ``root`` or a descendant (both already resolved)."""
    try:
        candidate.relative_to(root)
        return True
    except ValueError:
        return False
