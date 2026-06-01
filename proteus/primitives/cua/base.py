"""Computer-use (CUA) primitive — the terminal fallback surface.

When no skill, MCP connector, or tool can satisfy a request, the harness falls back to *computer use*: acting
on the machine the way a person would. Per the build plan, the CUA surface is built on OpenHands'
``openhands.tools`` (terminal / file editor / browser) rather than native screen+cursor control.

**Documented gap (deferred):** native screen control — moving the cursor, clicking pixels, reading the
framebuffer — is NOT implemented. ``CuaPrimitive`` exposes a *structured* computer-use surface (file
read/write/list + shell command); a ``browser`` action is declared but raises ``CuaUnsupported`` so the gap
is explicit rather than silently missing. Real pixel-level CUA is revisited after Milestone E (see the plan's
open decisions). The structured surface is enough for the resolution-chain fallback and is hermetically
testable; swapping in OpenHands' live browser/terminal tools later is a backend change behind this interface.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from proteus.primitives.base import Primitive, PrimitiveKind
from proteus.primitives.registry import PrimitiveRegistry, default_registry

CUA_ACTIONS = ("file_read", "file_write", "file_list", "shell", "browser")


class CuaResult(BaseModel):
    """Outcome of one computer-use action."""

    model_config = ConfigDict(extra="forbid")
    action: str
    ok: bool
    output: str = ""
    error: str | None = None


class CuaUnsupported(NotImplementedError):
    """Raised for computer-use actions that are documented-but-deferred (native screen control)."""


class CuaPrimitive(Primitive):
    """A structured computer-use surface (file + shell), the terminal fallback in the resolution chain."""

    kind = PrimitiveKind.CUA

    def __init__(
        self,
        name: str = "computer_use",
        description: str = "Acts on the machine (file + shell) as a fallback when no skill/MCP/tool fits.",
        *,
        workdir: Path | str | None = None,
        shell_timeout: float = 30.0,
    ) -> None:
        self.name = name
        self._description = description
        self._workdir = Path(workdir) if workdir else None
        self._shell_timeout = shell_timeout

    def describe(self) -> str:
        return self._description

    def act(self, action: str, **kwargs: object) -> CuaResult:
        """Dispatch one computer-use action. Unknown actions return ``ok=False``; browser is deferred."""
        if action == "file_read":
            return self._file_read(str(kwargs["path"]))
        if action == "file_write":
            return self._file_write(str(kwargs["path"]), str(kwargs["content"]))
        if action == "file_list":
            return self._file_list(str(kwargs.get("path", ".")))
        if action == "shell":
            return self._shell(str(kwargs["command"]))
        if action == "browser":
            # Documented gap: native browser/screen control is deferred (see module docstring).
            raise CuaUnsupported("native browser/screen control is deferred; use file/shell CUA actions")
        return CuaResult(action=action, ok=False, error=f"unknown CUA action {action!r}")

    def _resolve(self, path: str) -> Path:
        p = Path(path)
        return (self._workdir / p) if (self._workdir and not p.is_absolute()) else p

    def _file_read(self, path: str) -> CuaResult:
        try:
            text = self._resolve(path).read_text(encoding="utf-8")
            return CuaResult(action="file_read", ok=True, output=text)
        except Exception as e:  # noqa: BLE001 - a missing file is a failed action, not a crash
            return CuaResult(action="file_read", ok=False, error=repr(e))

    def _file_write(self, path: str, content: str) -> CuaResult:
        try:
            target = self._resolve(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return CuaResult(action="file_write", ok=True, output=str(target))
        except Exception as e:  # noqa: BLE001
            return CuaResult(action="file_write", ok=False, error=repr(e))

    def _file_list(self, path: str) -> CuaResult:
        try:
            entries = sorted(p.name for p in self._resolve(path).iterdir())
            return CuaResult(action="file_list", ok=True, output="\n".join(entries))
        except Exception as e:  # noqa: BLE001
            return CuaResult(action="file_list", ok=False, error=repr(e))

    def _shell(self, command: str) -> CuaResult:
        try:
            proc = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=self._shell_timeout,
                cwd=str(self._workdir) if self._workdir else None,
            )
            ok = proc.returncode == 0
            return CuaResult(
                action="shell",
                ok=ok,
                output=proc.stdout,
                error=None if ok else (proc.stderr or f"exit {proc.returncode}"),
            )
        except Exception as e:  # noqa: BLE001 - timeouts / spawn errors are failed actions
            return CuaResult(action="shell", ok=False, error=repr(e))

    def register(self, registry: PrimitiveRegistry | None = None) -> CuaPrimitive:
        (registry or default_registry()).register(self)
        return self


# The deferred-capability note, exported so callers/docs can surface the gap explicitly.
NATIVE_CUA_GAP = (
    "Native screen control (cursor movement, pixel clicks, framebuffer reads) is NOT implemented. "
    "Proteus CUA uses a structured file+shell surface via OpenHands tools; pixel-level CUA is deferred "
    "until after Milestone E."
)
