"""Built-in tool primitives shipped with Proteus (HTTP GET, file read).

These are intentionally small and dependency-light; richer tools (and ones the harness builds for itself)
register the same way. ``register_builtin_tools(registry)`` adds them to a primitive registry.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from proteus.primitives.registry import PrimitiveRegistry
from proteus.primitives.tools.base import ToolPrimitive

MAX_BYTES = 200_000  # cap reads/fetches so observations stay bounded


class HttpGetInput(BaseModel):
    url: str = Field(description="URL to fetch (http/https)")
    timeout_s: float = Field(default=10.0, ge=0.1, le=60.0)


def _http_get(url: str, timeout_s: float = 10.0) -> dict[str, Any]:
    if not url.startswith(("http://", "https://")):
        return {"ok": False, "error": "url must start with http:// or https://"}
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "proteus/0.1"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 - explicit scheme check
            body = resp.read(MAX_BYTES)
            return {
                "ok": True,
                "status": resp.status,
                "text": body.decode("utf-8", errors="replace"),
                "truncated": len(body) >= MAX_BYTES,
            }
    except Exception as e:  # noqa: BLE001 - tools return errors as data, never raise
        return {"ok": False, "error": repr(e)}


class FileReadInput(BaseModel):
    path: str = Field(description="Filesystem path to read")


def _file_read(path: str) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {"ok": False, "error": f"not a file: {path}"}
    try:
        data = p.read_bytes()[:MAX_BYTES]
        return {
            "ok": True,
            "text": data.decode("utf-8", errors="replace"),
            "truncated": p.stat().st_size > MAX_BYTES,
        }
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": repr(e)}


def http_get_tool() -> ToolPrimitive:
    return ToolPrimitive(
        name="http_get",
        description="Fetches the body of an http/https URL and returns its text (capped).",
        input_model=HttpGetInput,
        fn=_http_get,
    )


def file_read_tool() -> ToolPrimitive:
    return ToolPrimitive(
        name="file_read",
        description="Reads a local file and returns its text (capped).",
        input_model=FileReadInput,
        fn=_file_read,
    )


def register_builtin_tools(registry: PrimitiveRegistry) -> list[str]:
    """Register the built-in tools into ``registry``; return the registered names."""
    tools = [http_get_tool(), file_read_tool()]
    for t in tools:
        registry.register(t)
    return [t.name for t in tools]
