"""A3 acceptance tests for the LLM adapter.

Unit tests mock the OpenHands LLM (no network). A live integration test against local Ollama is included
but skipped unless PROTEUS_LIVE_OLLAMA=1 (and the model is pulled).
"""

from __future__ import annotations

import os

import pytest
from openhands.sdk import Message, TextContent  # real types for the fake-LLM tests
from pydantic import BaseModel

from proteus.llm import LLMAdapter, LLMJSONError, RoleConfig, default_role_configs
from proteus.llm.adapter import _extract_json, _ollama_chat_payload


class RouteOut(BaseModel):
    request_type: str
    confidence: float


# ---- pure helpers ----------------------------------------------------------------------------------


def test_extract_json_bare():
    assert _extract_json('{"a": 1}') == '{"a": 1}'


def test_extract_json_fenced_with_prose():
    raw = 'Sure!\n```json\n{"request_type": "question", "confidence": 0.9}\n```\nhope that helps'
    blob = _extract_json(raw)
    assert blob is not None and '"request_type"' in blob


def test_extract_json_nested_and_strings_with_braces():
    raw = 'noise {"a": {"b": "x}y"}, "c": 2} trailing'
    assert _extract_json(raw) == '{"a": {"b": "x}y"}, "c": 2}'


def test_extract_json_none():
    assert _extract_json("no json here") is None


# ---- role resolution -------------------------------------------------------------------------------


def test_default_roles_present():
    cfgs = default_role_configs()
    for role in (
        "driver",
        "conversation",
        "intent",
        "router",
        "supervisor",
        "subagent",
        "skill_author",
        "verifier",
        "embedding",
    ):
        assert role in cfgs


def test_driver_is_qwen_verifier_is_gemma():
    cfgs = default_role_configs()
    assert cfgs["driver"].model == "ollama/qwen3.6:35b-mlx"
    assert cfgs["conversation"].temperature == 0.7
    assert cfgs["conversation"].timeout == 60
    assert cfgs["conversation"].max_output_tokens == 768
    assert cfgs["intent"].temperature == 0
    assert cfgs["intent"].timeout == 5
    assert cfgs["intent"].max_output_tokens == 64
    assert cfgs["router"].temperature == 0
    assert cfgs["router"].timeout == 30
    assert cfgs["router"].max_output_tokens == 96
    assert cfgs["supervisor"].temperature == 0
    assert cfgs["supervisor"].timeout == 60
    assert cfgs["supervisor"].max_output_tokens == 768
    assert cfgs["verifier"].model == "ollama/gemma4:31b-mlx"
    # verifier must differ from driver → real multi-model gating
    assert cfgs["verifier"].model != cfgs["driver"].model


def test_backend_detection():
    assert RoleConfig(model="ollama/qwen3.6:35b-mlx").backend == "ollama"
    assert RoleConfig(model="gpt-4o-mini", base_url="https://api.openai.com/v1").backend == "openai"


def test_unknown_role_raises():
    with pytest.raises(KeyError):
        LLMAdapter().config_for("nope")


# ---- complete / complete_json with a fake LLM ------------------------------------------------------


class _FakeResp:
    def __init__(self, text):
        # Use the real Message/TextContent so _text_of's isinstance check passes.
        self.message = Message(role="assistant", content=[TextContent(text=text)])


class _FakeLLM:
    def __init__(self, text):
        self._text = text
        self.seen = None
        self.seen_options = None

    def completion(self, messages, **kwargs):
        self.seen = messages  # real list[Message] built by the adapter
        self.seen_options = kwargs
        return _FakeResp(self._text)


def _adapter_returning(text, monkeypatch):
    ad = LLMAdapter()
    fake = _FakeLLM(text)
    # Patch only the model resolution — message construction uses real OpenHands types.
    monkeypatch.setattr(ad, "llm_for", lambda role="driver": fake)
    ad._fake = fake  # type: ignore[attr-defined]  # test hook
    return ad


def test_complete_returns_text(monkeypatch):
    ad = _adapter_returning("hello world", monkeypatch)
    assert ad.complete("hi", role="driver") == "hello world"


def test_complete_forwards_completion_options(monkeypatch):
    ad = _adapter_returning("hello world", monkeypatch)
    ad.complete(
        "hi",
        role="driver",
        completion_options={"reasoning_effort": "none", "max_completion_tokens": 12},
    )
    assert ad._fake.seen_options == {  # type: ignore[attr-defined]
        "reasoning_effort": "none",
        "max_completion_tokens": 12,
    }


def test_stream_falls_back_to_complete_for_non_ollama(monkeypatch):
    ad = LLMAdapter({"conversation": RoleConfig(model="gpt-4o-mini")})
    fake = _FakeLLM("hello stream")
    monkeypatch.setattr(ad, "llm_for", lambda role="conversation": fake)
    assert list(ad.stream("hi", role="conversation")) == ["hello stream"]


def test_ollama_stream_payload_disables_thinking_and_caps_output():
    payload = _ollama_chat_payload(
        RoleConfig(
            model="ollama/qwen3.6:35b-mlx",
            base_url="http://localhost:11434",
            temperature=0.7,
            max_output_tokens=768,
        ),
        [{"role": "user", "content": "hello"}],
        "system prompt",
        {"reasoning_effort": "none", "max_completion_tokens": 42},
    )
    assert payload["model"] == "qwen3.6:35b-mlx"
    assert payload["think"] is False
    assert payload["stream"] is True
    assert payload["keep_alive"] == "30m"
    assert payload["messages"][0] == {"role": "system", "content": "system prompt"}
    assert payload["options"]["temperature"] == 0.7
    assert payload["options"]["num_predict"] == 42


def test_complete_json_validates(monkeypatch):
    ad = _adapter_returning('{"request_type": "question", "confidence": 0.8}', monkeypatch)
    out = ad.complete_json("classify this", RouteOut, role="router")
    assert isinstance(out, RouteOut)
    assert out.request_type == "question" and out.confidence == 0.8


def test_complete_json_requests_structured_response(monkeypatch):
    ad = _adapter_returning('{"request_type": "question", "confidence": 0.8}', monkeypatch)
    ad.complete_json(
        "classify this",
        RouteOut,
        role="router",
        completion_options={"reasoning_effort": "none"},
    )
    opts = ad._fake.seen_options  # type: ignore[attr-defined]
    assert opts["reasoning_effort"] == "none"
    assert opts["response_format"]["type"] == "json_schema"
    assert opts["response_format"]["json_schema"]["name"] == "RouteOut"
    assert "request_type" in opts["response_format"]["json_schema"]["schema"]["properties"]


def test_complete_json_raises_on_garbage(monkeypatch):
    ad = _adapter_returning("I cannot do that", monkeypatch)
    with pytest.raises(LLMJSONError):
        ad.complete_json("classify", RouteOut, role="router")


# ---- live integration (opt-in) ---------------------------------------------------------------------


@pytest.mark.skipif(
    os.getenv("PROTEUS_LIVE_OLLAMA") != "1",
    reason="set PROTEUS_LIVE_OLLAMA=1 to run live local-model tests",
)
def test_live_ollama_complete():
    ad = LLMAdapter()
    out = ad.complete("Reply with exactly: OK", role="driver")
    assert "OK" in out.upper()


@pytest.mark.skipif(
    os.getenv("PROTEUS_LIVE_OLLAMA") != "1",
    reason="set PROTEUS_LIVE_OLLAMA=1 + pull an embedding model to run",
)
def test_live_ollama_embed():
    ad = LLMAdapter()
    vecs = ad.embed(["hello", "world"], role="embedding")
    assert len(vecs) == 2 and len(vecs[0]) > 0
