"""A4 acceptance: config store + harness_version stability/change-detection."""

from __future__ import annotations

import proteus.config as cfg
from proteus.config import store


def test_harness_version_format():
    v = cfg.harness_version()
    assert v.startswith("sha256:") and len(v) == len("sha256:") + 12


def test_harness_version_stable():
    assert cfg.harness_version() == cfg.harness_version()


def test_harness_version_changes_then_reverts(tmp_path, monkeypatch):
    """Editing a prompt changes the version; reverting restores it (content-addressed, not mtime)."""
    prompt = store.PROMPTS_DIR / "router.md"
    original = prompt.read_text(encoding="utf-8")
    before = cfg.harness_version()
    try:
        prompt.write_text(original + "\nEXTRA LINE\n", encoding="utf-8")
        changed = cfg.harness_version()
        assert changed != before
    finally:
        prompt.write_text(original, encoding="utf-8")
    assert cfg.harness_version() == before


def test_role_configs_match_project_defaults():
    roles = cfg.role_configs()
    assert roles["driver"].model == "ollama/qwen3.6:35b-mlx"
    assert roles["conversation"].model == "ollama/qwen3.6:35b-mlx"
    assert roles["conversation"].temperature == 0.7
    assert roles["conversation"].timeout == 60
    assert roles["conversation"].max_output_tokens == 768
    assert roles["intent"].temperature == 0
    assert roles["intent"].timeout == 5
    assert roles["intent"].max_output_tokens == 64
    assert roles["router"].temperature == 0
    assert roles["router"].timeout == 30
    assert roles["router"].max_output_tokens == 96
    assert roles["supervisor"].temperature == 0
    assert roles["supervisor"].timeout == 60
    assert roles["supervisor"].max_output_tokens == 768
    assert roles["verifier"].model == "ollama/gemma4:31b-mlx"
    assert roles["verifier"].model != roles["driver"].model


def test_get_prompt_roundtrip():
    text = cfg.get_prompt("router")
    assert "router" in text.lower()


def test_get_prompt_missing_raises():
    import pytest

    with pytest.raises(cfg.ConfigError):
        cfg.get_prompt("does-not-exist")


def test_reward_weights_present():
    w = cfg.reward_weights()["weights"]
    for key in ("verification", "outcome", "skill_efficacy", "efficiency", "feedback"):
        assert key in w


def test_load_bundle_consistent():
    bundle = cfg.load()
    # load() is cached; its version should match a fresh hash of the current editable set
    assert bundle.version == cfg.harness_version()
    assert bundle.get_model("driver").model == "ollama/qwen3.6:35b-mlx"
