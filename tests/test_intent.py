"""Fast intent gate tests."""

from __future__ import annotations

from proteus.intent import IntentGate


def test_intent_gate_keeps_questions_conversational():
    out = IntentGate().classify("Is this how normal harnesses handle it?")
    assert out.mode == "conversation"
    assert out.request_type == "question"


def test_intent_gate_routes_explicit_implementation_to_agent():
    out = IntentGate().classify("Please implement this plan and run the tests.")
    assert out.mode == "agent"
    assert out.request_type == "build"


def test_intent_gate_routes_config_changes_to_agent_config():
    out = IntentGate().classify("Update models.yaml and lower the router timeout.")
    assert out.mode == "agent"
    assert out.request_type == "config"


def test_intent_gate_short_chat_stays_fast():
    out = IntentGate().classify("test!")
    assert out.mode == "conversation"
    assert out.request_type == "conversation"
