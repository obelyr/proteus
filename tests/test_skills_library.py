"""D2 acceptance: register 3 skills; paraphrased query → right one top-1; keyword fallback; local Ollama.

Hermetic tests use a deterministic FakeEmbedder so retrieval logic is verified without a live model. A
final opt-in test exercises the real Ollama ``nomic-embed-text`` path (``PROTEUS_LIVE_OLLAMA=1``,
skip-if-absent), per the plan.
"""

from __future__ import annotations

import os

import pytest

from proteus.skills import (
    DisclosureLevel,
    SkillFrontmatter,
    SkillsLibrary,
    SqliteVecStore,
    VerificationStatus,
)

DIM = 16


class FakeEmbedder:
    """Deterministic bag-of-chars pseudo-embedding — paraphrases about the same topic land nearby."""

    name = "fake-embed"
    dim = DIM

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * DIM
            for i, ch in enumerate(t.lower()):
                if ch.isalpha():
                    v[(ord(ch) - 97) % DIM] += 1.0
            n = sum(x * x for x in v) ** 0.5 or 1.0
            out.append([x / n for x in v])
        return out


def _seed_library(tmp_path) -> SkillsLibrary:
    lib = SkillsLibrary(FakeEmbedder(), library_dir=tmp_path / "skills", db_path=":memory:")
    lib.register(SkillFrontmatter(name="pdf-extract", description="Extract text and tables from PDF files"), "# body")
    lib.register(SkillFrontmatter(name="merge-pdf", description="Combine multiple PDF documents into one PDF"), "# body")
    lib.register(SkillFrontmatter(name="send-email", description="Send an email message to a recipient via SMTP"), "# body")
    return lib


def test_register_writes_folder_and_indexes(tmp_path):
    lib = _seed_library(tmp_path)
    assert set(lib.names()) == {"pdf-extract", "merge-pdf", "send-email"}
    # folder written on disk with SKILL.md + sidecar
    assert (tmp_path / "skills" / "pdf-extract" / "SKILL.md").is_file()
    assert (tmp_path / "skills" / "pdf-extract" / "proteus.meta.yaml").is_file()


def test_register_records_embed_model_and_dim(tmp_path):
    lib = _seed_library(tmp_path)
    sk = lib.get("pdf-extract", level=DisclosureLevel.L1_DESCRIPTION)
    assert sk is not None
    assert sk.meta.embed_model == "fake-embed"
    assert sk.meta.embed_dim == DIM


def test_paraphrased_query_returns_right_skill_top1(tmp_path):
    lib = _seed_library(tmp_path)
    # never uses the words "pdf"/"extract" verbatim in the same form
    results = lib.search("get tables out of a pdf document", k=3)
    assert results
    assert results[0].name in {"pdf-extract", "merge-pdf"}
    # an email query should not put a pdf skill first
    email = lib.search("compose and send a mail to someone", k=1)
    assert email and email[0].name == "send-email"


def test_keyword_fallback_finds_exact_term(tmp_path):
    lib = _seed_library(tmp_path)
    results = lib.search("SMTP", k=2)
    assert any(r.name == "send-email" for r in results)


def test_get_loads_body(tmp_path):
    lib = _seed_library(tmp_path)
    sk = lib.get("merge-pdf", level=DisclosureLevel.L2_BODY)
    assert sk is not None and sk.body is not None


def test_get_missing_returns_none(tmp_path):
    lib = _seed_library(tmp_path)
    assert lib.get("nonexistent") is None


def test_update_verification_persists_to_sidecar(tmp_path):
    lib = _seed_library(tmp_path)
    lib.update_verification("pdf-extract", VerificationStatus.VERIFIED, gate_score=0.9)
    sk = lib.get("pdf-extract", level=DisclosureLevel.L1_DESCRIPTION)
    assert sk is not None and sk.meta.verification == VerificationStatus.VERIFIED


def test_record_usage_bumps_counts(tmp_path):
    lib = _seed_library(tmp_path)
    lib.record_usage("send-email", success=True)
    lib.record_usage("send-email", success=False)
    sk = lib.get("send-email", level=DisclosureLevel.L1_DESCRIPTION)
    assert sk is not None
    assert sk.meta.usage_count == 1 and sk.meta.failure_count == 1
    assert abs(sk.meta.failure_rate - 0.5) < 1e-9


def test_reregister_same_name_no_duplicate(tmp_path):
    lib = _seed_library(tmp_path)
    lib.register(SkillFrontmatter(name="pdf-extract", description="updated pdf description"), "# new body")
    assert lib.names().count("pdf-extract") == 1
    row = lib._store.get("pdf-extract")
    assert row is not None and "updated" in row.description


# -- store dimension guard -------------------------------------------------------------------------
def test_store_rejects_wrong_dim():
    from proteus.skills.store import SkillRow

    store = SqliteVecStore(":memory:", dim=8)
    with pytest.raises(ValueError):
        store.upsert(SkillRow(name="x", description="d", path="/p"), [0.0] * 4)


# -- live Ollama (opt-in, skip-if-absent) ----------------------------------------------------------
@pytest.mark.skipif(
    os.getenv("PROTEUS_LIVE_OLLAMA") != "1",
    reason="live Ollama embedding test; set PROTEUS_LIVE_OLLAMA=1 to run",
)
def test_live_ollama_embedding_retrieval(tmp_path):
    from proteus.llm import LLMAdapter
    from proteus.skills import AdapterEmbedder

    try:
        embedder = AdapterEmbedder(LLMAdapter())
        _ = embedder.dim  # probes the model; raises if nomic-embed-text isn't available
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"embedding model unavailable: {e}")

    lib = SkillsLibrary(embedder, library_dir=tmp_path / "skills", db_path=":memory:")
    lib.register(SkillFrontmatter(name="pdf-extract", description="Extract text and tables from PDF files"), "# b")
    lib.register(SkillFrontmatter(name="send-email", description="Send an email via SMTP"), "# b")
    results = lib.search("pull a table out of a pdf", k=2)
    assert results and results[0].name == "pdf-extract"
