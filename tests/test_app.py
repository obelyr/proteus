"""B6 acceptance: end-to-end orchestration (mocked LLM) + UI wiring + a tagged trace per turn."""

from __future__ import annotations

from proteus.app import ProteusApp
from proteus.router import Router
from proteus.supervisor import Supervisor
from proteus.trace import read_traces


class _StubAdapter:
    """Drives router + supervisor deterministically by inspecting the schema requested."""

    def __init__(self, router_out, supervisor_out):
        self._router_out = router_out
        self._supervisor_out = supervisor_out

    def complete_json(self, prompt, schema, *, role="driver", system=None):
        if role == "router":
            return schema.model_validate(self._router_out)
        if role == "supervisor":
            return schema.model_validate(self._supervisor_out)
        raise AssertionError(f"unexpected role {role}")


def _app(router_out, supervisor_out, trace_dir):
    ad = _StubAdapter(router_out, supervisor_out)
    return ProteusApp(
        adapter=ad,
        router=Router(ad),
        supervisor=Supervisor(ad),
        trace_dir=trace_dir,
    )


def test_direct_response_end_to_end(tmp_path):
    app = _app(
        {"request_type": "question", "confidence": 0.95},
        {"solution_type": "direct_response", "response": "Paris"},
        tmp_path,
    )
    out = app.handle("capital of France?", session_id="s1")
    assert out.solution_type == "direct_response"
    assert out.text == "Paris"
    assert out.harness_version.startswith("sha256:")

    recs = read_traces(tmp_path)
    assert len(recs) == 1
    r = recs[0]
    assert r.outcome.value == "success"
    kinds = [d.kind.value for d in r.decisions]
    assert kinds == ["router", "supervisor", "resolution_tier"]
    assert r.response_digest == "Paris"


def test_clarification_end_to_end(tmp_path):
    app = _app(
        {"request_type": "build", "confidence": 0.6},
        {"solution_type": "clarification_request", "questions": ["which file?", "what format?"]},
        tmp_path,
    )
    out = app.handle("convert it", session_id="s1")
    assert out.solution_type == "clarification_request"
    assert "which file?" in out.text and "what format?" in out.text


def test_session_history_threads(tmp_path):
    app = _app(
        {"request_type": "conversation", "confidence": 0.9},
        {"solution_type": "direct_response", "response": "hi there"},
        tmp_path,
    )
    app.handle("hello", session_id="s1")
    app.handle("hello again", session_id="s1")
    session = app.handler.get_session("s1")
    # 2 user + 2 assistant turns
    assert len(session.history) == 4
    assert read_traces(tmp_path).__len__() == 2


def test_unwired_solution_type_is_handled_gracefully(tmp_path):
    app = _app(
        {"request_type": "build", "confidence": 0.9},
        {"solution_type": "skill_build"},  # supervisor will raise NotImplementedError
        tmp_path,
    )
    out = app.handle("build a thing", session_id="s1")
    assert out.solution_type == "error"
    recs = read_traces(tmp_path)
    assert recs[0].outcome.value == "failed"
    assert recs[0].errors


def test_ui_app_imports_and_has_routes():
    from proteus.ui import app as ui_app

    paths = {r.path for r in ui_app.routes}
    assert "/" in paths and "/health" in paths
