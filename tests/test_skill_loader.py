"""D1 acceptance: load an example skill, round-trip frontmatter + sidecar, L1-without-body."""

from __future__ import annotations

from pathlib import Path

import pytest

from proteus.skills import (
    DisclosureLevel,
    ProteusMeta,
    SkillFormatError,
    SkillFrontmatter,
    VerificationStatus,
    load_skill,
    render_skill_md,
    split_frontmatter,
    write_skill,
)

_VENDOR_PDF = Path("vendor/skills/skills/pdf")


# -- loading a real vendored skill ----------------------------------------------------------------
def test_load_vendored_pdf_skill_l2():
    sk = load_skill(_VENDOR_PDF, level=DisclosureLevel.L2_BODY)
    assert sk.name == "pdf"
    assert "PDF" in sk.description
    assert sk.body is not None and "PDF Processing Guide" in sk.body
    # no Proteus sidecar in the vendored copy -> default unverified meta
    assert sk.meta.verification == VerificationStatus.UNVERIFIED


def test_l1_does_not_read_body():
    """Level 1 = description only: body and resources stay None (progressive disclosure)."""
    sk = load_skill(_VENDOR_PDF, level=DisclosureLevel.L1_DESCRIPTION)
    assert sk.name == "pdf"
    assert sk.description
    assert sk.body is None
    assert sk.resources is None


def test_l3_surfaces_resource_paths():
    sk = load_skill(_VENDOR_PDF, level=DisclosureLevel.L3_RESOURCES)
    assert sk.resources is not None
    names = {p.name for p in sk.resources}
    # pdf skill ships extra files/dirs (e.g. LICENSE.txt, reference/forms md) — SKILL.md is excluded
    assert "SKILL.md" not in names
    assert len(sk.resources) >= 1


# -- frontmatter parsing --------------------------------------------------------------------------
def test_split_frontmatter_ok():
    fm, body = split_frontmatter("---\nname: x\ndescription: y\n---\n\nhello body\n")
    assert fm == {"name": "x", "description": "y"}
    assert body.strip() == "hello body"


def test_missing_frontmatter_raises():
    with pytest.raises(SkillFormatError):
        split_frontmatter("no frontmatter here")


def test_unterminated_frontmatter_raises():
    with pytest.raises(SkillFormatError):
        split_frontmatter("---\nname: x\n")


def test_missing_skill_md_raises(tmp_path):
    with pytest.raises(SkillFormatError):
        load_skill(tmp_path)


# -- round-trip write + sidecar -------------------------------------------------------------------
def test_write_then_load_roundtrip(tmp_path):
    fm = SkillFrontmatter(name="greeter", description="Greets the user by name.", license="MIT")
    meta = ProteusMeta(verification=VerificationStatus.VERIFIED, usage_count=3, version=2)
    out = write_skill(tmp_path / "greeter", fm, "# Greeter\n\nSay hello.\n", meta)

    sk = load_skill(out, level=DisclosureLevel.L3_RESOURCES)
    assert sk.name == "greeter"
    assert sk.frontmatter.license == "MIT"
    assert sk.body is not None and "Say hello." in sk.body
    # sidecar round-trips
    assert sk.meta.verification == VerificationStatus.VERIFIED
    assert sk.meta.usage_count == 3 and sk.meta.version == 2
    # the sidecar file itself is not exposed as a resource
    assert all(p.name != "proteus.meta.yaml" for p in (sk.resources or []))


def test_render_skill_md_is_spec_compliant():
    fm = SkillFrontmatter(name="x", description="does x")
    md = render_skill_md(fm, "body text")
    assert md.startswith("---\n")
    fm2, body = split_frontmatter(md)
    assert fm2["name"] == "x" and fm2["description"] == "does x"
    assert body.strip() == "body text"


def test_failure_rate_computed():
    m = ProteusMeta(usage_count=3, failure_count=1)
    assert abs(m.failure_rate - 0.25) < 1e-9
    assert ProteusMeta().failure_rate == 0.0
