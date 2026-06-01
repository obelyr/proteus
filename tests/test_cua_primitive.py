"""E2 acceptance: no skill/MCP/tool path → CUA completes a simple file action; native gap documented."""

from __future__ import annotations

import pytest

from proteus.primitives import PrimitiveKind, PrimitiveRegistry, ResolutionTier
from proteus.primitives.cua import (
    NATIVE_CUA_GAP,
    CuaPrimitive,
    CuaUnsupported,
)


def test_cua_is_a_cua_primitive():
    cua = CuaPrimitive()
    assert cua.kind == PrimitiveKind.CUA
    assert "fallback" in cua.describe().lower()


def test_file_write_then_read(tmp_path):
    cua = CuaPrimitive(workdir=tmp_path)
    w = cua.act("file_write", path="notes/hello.txt", content="hi proteus")
    assert w.ok is True
    r = cua.act("file_read", path="notes/hello.txt")
    assert r.ok is True and r.output == "hi proteus"


def test_file_list(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "b.txt").write_text("y")
    cua = CuaPrimitive(workdir=tmp_path)
    result = cua.act("file_list", path=".")
    assert result.ok is True
    assert "a.txt" in result.output and "b.txt" in result.output


def test_file_read_missing_is_failed_not_crash(tmp_path):
    cua = CuaPrimitive(workdir=tmp_path)
    result = cua.act("file_read", path="nope.txt")
    assert result.ok is False and result.error


def test_shell_action(tmp_path):
    cua = CuaPrimitive(workdir=tmp_path)
    result = cua.act("shell", command="echo proteus-cua")
    assert result.ok is True
    assert "proteus-cua" in result.output


def test_shell_failure_reports_error(tmp_path):
    cua = CuaPrimitive(workdir=tmp_path)
    result = cua.act("shell", command="exit 3")
    assert result.ok is False and result.error


def test_unknown_action_is_failed():
    result = CuaPrimitive().act("teleport")
    assert result.ok is False and "unknown" in result.error


def test_browser_gap_is_explicit():
    """Native browser/screen control is a documented, explicit gap — it must RAISE, not silently no-op."""
    with pytest.raises(CuaUnsupported):
        CuaPrimitive().act("browser", url="https://example.com")
    assert "deferred" in NATIVE_CUA_GAP.lower()


def test_registry_discovery_as_cua():
    reg = PrimitiveRegistry()
    CuaPrimitive().register(reg)
    assert reg.exists("computer_use")
    assert reg.get("computer_use").kind == PrimitiveKind.CUA
    assert "computer_use" in reg.names(PrimitiveKind.CUA)


def test_cua_is_the_terminal_resolution_tier():
    # the resolution chain's last tier is CUA (after build) — confirms CUA is the documented fallback
    assert ResolutionTier.CUA.value == "cua"
    from proteus.primitives import TIER_ORDER

    assert TIER_ORDER[-1] == ResolutionTier.CUA
