"""B1 acceptance: every SignalType has a model; round-trip + malformed handling with hints."""

from __future__ import annotations

from proteus.signals import (
    SIGNAL_MODELS,
    DirectResponse,
    RouterResponse,
    SchemaError,
    SignalType,
    UserMessage,
    validate,
)


def test_every_signal_type_has_a_model():
    for st in SignalType:
        assert st in SIGNAL_MODELS, f"{st} missing a model"


def test_models_carry_correct_discriminator():
    for st, model in SIGNAL_MODELS.items():
        inst = model.model_construct()  # type field default == its SignalType
        assert inst.type == st


def test_roundtrip_user_message():
    sig = UserMessage(text="hello", session_id="s1")
    raw = sig.model_dump(mode="json")
    out = validate(raw)
    assert isinstance(out, UserMessage)
    assert out.text == "hello" and out.session_id == "s1"


def test_validate_router_response():
    out = validate(
        {"type": "router_response", "request_type": "question", "confidence": 0.9}
    )
    assert isinstance(out, RouterResponse)
    assert out.request_type == "question"


def test_validate_direct_response():
    out = validate({"type": "direct_response", "text": "hi"})
    assert isinstance(out, DirectResponse)


def test_missing_type_returns_schema_error_with_hint():
    out = validate({"text": "no type here"})
    assert isinstance(out, SchemaError)
    assert "type" in out.message
    assert out.hint and "user_message" in out.hint


def test_unknown_type_returns_schema_error():
    out = validate({"type": "bogus"})
    assert isinstance(out, SchemaError)
    assert out.signal_type == "bogus"
    assert out.hint and "valid types" in out.hint


def test_bad_field_returns_schema_error_with_schema_hint():
    # confidence out of range → validation error, with the expected schema in the hint
    out = validate({"type": "router_response", "request_type": "question", "confidence": 5})
    assert isinstance(out, SchemaError)
    assert out.signal_type == "router_response"
    assert out.hint and "properties" in out.hint


def test_non_dict_returns_schema_error():
    out = validate("not a dict")  # type: ignore[arg-type]
    assert isinstance(out, SchemaError)


def test_extra_fields_forbidden():
    out = validate({"type": "direct_response", "text": "hi", "surprise": 1})
    assert isinstance(out, SchemaError)
