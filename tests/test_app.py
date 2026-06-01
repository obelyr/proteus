"""B6 acceptance: end-to-end orchestration (mocked LLM) + UI wiring + a tagged trace per turn."""

from __future__ import annotations

from fastapi.testclient import TestClient

from proteus.app import ProteusApp, TurnResult, TurnStatus, TurnToken
from proteus.router import Router
from proteus.supervisor import Supervisor
from proteus.trace import read_traces


class _StubAdapter:
    """Drives router + supervisor deterministically by inspecting the schema requested."""

    def __init__(self, router_out, supervisor_out):
        self._router_out = router_out
        self._supervisor_out = supervisor_out

    def complete_json(self, prompt, schema, *, role="driver", system=None, completion_options=None):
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
    statuses = []
    out = app.handle("capital of France?", session_id="s1", on_status=statuses.append)
    assert out.solution_type == "direct_response"
    assert out.text == "Paris"
    assert out.harness_version.startswith("sha256:")
    assert [s.stage for s in statuses] == ["routing", "supervising", "responding"]
    assert all(s.task_id == out.task_id for s in statuses)
    assert all(s.elapsed_s >= 0 for s in statuses)

    recs = read_traces(tmp_path)
    assert len(recs) == 1
    r = recs[0]
    assert r.outcome.value == "success"
    kinds = [d.kind.value for d in r.decisions]
    assert kinds == ["router", "supervisor", "resolution_tier"]
    assert r.response_digest == "Paris"
    assert r.timing.started_at is not None
    assert r.timing.ended_at is not None
    assert r.timing.latency_s is not None and r.timing.latency_s >= 0
    assert r.decisions[0].detail["latency_s"] >= 0
    assert r.decisions[1].detail["latency_s"] >= 0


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


def test_streaming_conversation_lane_skips_router_supervisor(tmp_path):
    class _StreamingResponder:
        def stream(self, text, history):
            assert text == "hello"
            assert history == []
            yield "hi"
            yield " there"

    app = ProteusApp(
        adapter=_StubAdapter(
            {"request_type": "question", "confidence": 0.95},
            {"solution_type": "direct_response", "response": "should not run"},
        ),
        trace_dir=tmp_path,
        conversation_responder=_StreamingResponder(),
    )
    statuses = []
    tokens = []
    out = app.handle_stream(
        "hello",
        session_id="s1",
        on_status=statuses.append,
        on_token=tokens.append,
    )

    assert out.text == "hi there"
    assert out.solution_type == "conversation"
    assert out.lane == "conversation"
    assert [s.stage for s in statuses] == ["routing", "responding"]
    assert [t.text for t in tokens] == ["hi", " there"]
    assert all(t.task_id == out.task_id for t in tokens)

    recs = read_traces(tmp_path)
    assert len(recs) == 1
    r = recs[0]
    assert [d.kind.value for d in r.decisions] == ["router", "resolution_tier"]
    assert r.decisions[0].detail["source"] == "intent_gate"
    assert r.decisions[0].detail["lane"] == "conversation"
    assert r.decisions[1].detail["tier"] == "conversation"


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


def test_ui_websocket_sends_status_before_final(monkeypatch):
    from proteus.ui import server

    class _StatusApp:
        def handle_stream(self, text, *, session_id="default", on_status=None, on_token=None):
            assert text == "hello"
            assert session_id.startswith("ws-")
            assert on_status is not None
            assert on_token is not None
            on_status(TurnStatus(stage="routing", task_id="task-1", elapsed_s=0.0))
            on_status(TurnStatus(stage="responding", task_id="task-1", elapsed_s=0.1))
            on_token(TurnToken(text="hi", task_id="task-1", elapsed_s=0.2))
            on_token(TurnToken(text=" there", task_id="task-1", elapsed_s=0.3))
            return TurnResult(
                text="hi there",
                solution_type="conversation",
                task_id="task-1",
                harness_version="sha256:test",
                lane="conversation",
            )

    monkeypatch.setattr(server, "_proteus", _StatusApp())

    with TestClient(server.app) as client:
        with client.websocket_connect("/ws") as socket:
            socket.send_text("hello")
            messages = [socket.receive_json() for _ in range(5)]

    assert [m["type"] for m in messages] == ["status", "status", "token", "token", "final"]
    assert [m["stage"] for m in messages[:2]] == ["routing", "responding"]
    assert [m["text"] for m in messages[2:4]] == ["hi", " there"]
    assert messages[-1]["text"] == "hi there"
    assert messages[-1]["task_id"] == "task-1"
    assert messages[-1]["lane"] == "conversation"
