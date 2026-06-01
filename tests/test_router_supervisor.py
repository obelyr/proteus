"""B4/B5 acceptance: router classification + supervisor decisions (mocked LLM; live opt-in)."""

from __future__ import annotations

import os

import pytest

from proteus.context import assemble_payload
from proteus.router import Router
from proteus.service_handler import Session
from proteus.signals import RouterResponse, SupervisorResponse
from proteus.supervisor import Supervisor


class _StubAdapter:
    """Returns a pre-baked pydantic object from complete_json, ignoring the prompt."""

    def __init__(self, obj=None, raise_json=False):
        self._obj = obj
        self._raise = raise_json
        self.calls = []

    def complete_json(self, prompt, schema, *, role="driver", system=None, completion_options=None):
        from proteus.llm import LLMJSONError

        self.calls.append(
            {
                "prompt": prompt,
                "role": role,
                "system": system,
                "completion_options": completion_options,
            }
        )
        if self._raise:
            raise LLMJSONError("boom")
        return schema.model_validate(self._obj)


# ---- router -----------------------------------------------------------------------------------------


def test_router_classifies_question():
    ad = _StubAdapter({"request_type": "question", "confidence": 0.95})
    r = Router(ad)
    out = r.route("what is 2+2?")
    assert isinstance(out, RouterResponse)
    assert out.request_type == "question" and out.confidence == 0.95


def test_router_uses_control_plane_completion_options():
    ad = _StubAdapter({"request_type": "question", "confidence": 0.95})
    Router(ad).route("what is 2+2?")
    opts = ad.calls[0]["completion_options"]
    assert opts["reasoning_effort"] == "none"
    assert opts["max_completion_tokens"] == 96


def test_router_invalid_type_coerced_to_question():
    ad = _StubAdapter({"request_type": "nonsense", "confidence": 0.7})
    out = Router(ad).route("hmm")
    assert out.request_type == "question"


def test_router_skill_existence_probe():
    ad = _StubAdapter(
        {"request_type": "build", "confidence": 0.8, "involves_skill": True, "skill_name": "pdf"}
    )
    r = Router(ad, skill_exists=lambda name: name == "pdf")
    out = r.route("extract a pdf")
    assert out.involves_skill and out.skill_name == "pdf" and out.skill_exists is True


def test_router_json_failure_falls_back():
    out = Router(_StubAdapter(raise_json=True)).route("anything")
    assert out.request_type == "question" and out.confidence == 0.2


# ---- supervisor -------------------------------------------------------------------------------------


def _payload(text="hi", request_type="question"):
    session = Session(session_id="s1")
    router = RouterResponse(request_type=request_type, confidence=0.9)
    return assemble_payload(text, router, session)


def test_supervisor_direct_response():
    ad = _StubAdapter({"solution_type": "direct_response", "response": "4"})
    out = Supervisor(ad).decide(_payload("what is 2+2?"))
    assert isinstance(out, SupervisorResponse)
    assert out.solution_type == "direct_response"
    assert out.spec["response"] == "4"


def test_supervisor_uses_control_plane_completion_options():
    ad = _StubAdapter({"solution_type": "direct_response", "response": "4"})
    Supervisor(ad).decide(_payload("what is 2+2?"))
    opts = ad.calls[0]["completion_options"]
    assert opts["reasoning_effort"] == "none"
    assert opts["max_completion_tokens"] == 768


def test_supervisor_clarification():
    ad = _StubAdapter(
        {"solution_type": "clarification_request", "questions": ["which file?", "what format?"]}
    )
    out = Supervisor(ad).decide(_payload("convert it"))
    assert out.solution_type == "clarification_request"
    assert len(out.spec["questions"]) == 2


def test_supervisor_unwired_type_raises():
    ad = _StubAdapter({"solution_type": "skill_build"})
    with pytest.raises(NotImplementedError):
        Supervisor(ad).decide(_payload("build something"))


def test_supervisor_json_failure_asks_clarification():
    out = Supervisor(_StubAdapter(raise_json=True)).decide(_payload("???"))
    assert out.solution_type == "clarification_request"
    assert out.spec["questions"]


# ---- live (opt-in) ----------------------------------------------------------------------------------


@pytest.mark.skipif(os.getenv("PROTEUS_LIVE_OLLAMA") != "1", reason="set PROTEUS_LIVE_OLLAMA=1")
def test_live_router_and_supervisor():
    r = Router()
    out = r.route("what is the capital of France?")
    assert out.request_type in {"question", "conversation"}
    s = Supervisor()
    dec = s.decide(_payload("what is the capital of France?"))
    assert dec.solution_type in {"direct_response", "clarification_request"}
