"""D8 acceptance: skill-solvable never reaches build; no-skill+MCP resolves via MCP; order asserted."""

from __future__ import annotations

from proteus.primitives import (
    CapabilityResolver,
    ResolutionTier,
    skill_probe_from_library,
)
from proteus.skills import SkillFrontmatter, SkillsLibrary


def test_tier_order_is_fixed():
    assert [t.value for t in CapabilityResolver.order()] == ["skill", "mcp", "tool", "build", "cua"]


def test_skill_solvable_never_reaches_build():
    calls = []

    def skill(req):
        calls.append("skill")
        return "greeter"

    def mcp(req):
        calls.append("mcp")
        return "should-not-be-called"

    r = CapabilityResolver(skill_probe=skill, mcp_probe=mcp).resolve("greet someone")
    assert r.tier == ResolutionTier.SKILL
    assert r.capability == "greeter"
    # short-circuits at the first matching tier — mcp/tool never consulted
    assert calls == ["skill"]


def test_no_skill_resolves_via_mcp():
    r = CapabilityResolver(
        skill_probe=lambda req: None,
        mcp_probe=lambda req: "weather-server",
        tool_probe=lambda req: "should-not-reach",
    ).resolve("what's the weather")
    assert r.tier == ResolutionTier.MCP
    assert r.capability == "weather-server"


def test_falls_through_to_tool():
    r = CapabilityResolver(
        skill_probe=lambda req: None,
        mcp_probe=lambda req: None,
        tool_probe=lambda req: "http_get",
    ).resolve("fetch a url")
    assert r.tier == ResolutionTier.TOOL
    assert r.capability == "http_get"


def test_nothing_reusable_falls_to_build():
    r = CapabilityResolver().resolve("do something brand new")
    assert r.tier == ResolutionTier.BUILD
    assert r.capability is None


def test_probe_order_is_skill_then_mcp_then_tool():
    order = []
    CapabilityResolver(
        skill_probe=lambda req: (order.append("skill"), None)[1],
        mcp_probe=lambda req: (order.append("mcp"), None)[1],
        tool_probe=lambda req: (order.append("tool"), None)[1],
    ).resolve("x")
    assert order == ["skill", "mcp", "tool"]


# -- skill probe backed by the real library ------------------------------------------------------
class _FakeEmbedder:
    name = "fake"
    dim = 8

    def embed(self, texts):
        out = []
        for t in texts:
            v = [0.0] * 8
            for i, ch in enumerate(t.lower()):
                if ch.isalpha():
                    v[(ord(ch) - 97) % 8] += 1.0
            n = sum(x * x for x in v) ** 0.5 or 1.0
            out.append([x / n for x in v])
        return out


def test_library_skill_probe_resolves_when_skill_exists(tmp_path):
    lib = SkillsLibrary(_FakeEmbedder(), library_dir=tmp_path / "skills", db_path=":memory:")
    lib.register(SkillFrontmatter(name="pdf-extract", description="Extract text from PDF files"), "# body")

    resolver = CapabilityResolver(skill_probe=skill_probe_from_library(lib))
    r = resolver.resolve("extract text from a pdf document")
    assert r.tier == ResolutionTier.SKILL
    assert r.capability == "pdf-extract"


def test_library_skill_probe_falls_to_build_when_empty(tmp_path):
    lib = SkillsLibrary(_FakeEmbedder(), library_dir=tmp_path / "skills", db_path=":memory:")
    resolver = CapabilityResolver(skill_probe=skill_probe_from_library(lib))
    r = resolver.resolve("anything at all")
    assert r.tier == ResolutionTier.BUILD
