"""B2 acceptance: event bus dispatch, task/trace lifecycle, harness_version tagging, malformed bounce."""

from __future__ import annotations

import proteus.config as cfg
from proteus.service_handler import ServiceHandler
from proteus.signals import DirectResponse, SchemaError, SignalType, UserMessage
from proteus.trace import Outcome, read_traces


def test_start_task_tags_harness_version():
    h = ServiceHandler()
    ctx = h.start_task("s1")
    assert ctx.collector.record.harness_version == cfg.harness_version()
    assert ctx.session.session_id == "s1"


def test_user_message_to_direct_response_echoes(tmp_path):
    h = ServiceHandler(trace_dir=tmp_path)
    captured: list[str] = []

    def on_user_message(sig: UserMessage, ctx):
        # simulate the (later) router+supervisor deciding direct_response
        ctx.record_router({"request_type": "question"})
        ctx.record_supervisor({"solution_type": "direct_response"})
        return h.dispatch(DirectResponse(text=f"echo: {sig.text}"), ctx)

    def on_direct_response(sig: DirectResponse, ctx):
        captured.append(sig.text)
        ctx.session.add_turn("assistant", sig.text)
        return sig.text

    h.register_handler(SignalType.USER_MESSAGE, on_user_message)
    h.register_handler(SignalType.DIRECT_RESPONSE, on_direct_response)

    ctx = h.start_task("s1")
    out = h.dispatch(UserMessage(text="hello"), ctx)
    h.finish_task(ctx, Outcome.SUCCESS, response_digest=out)

    assert out == "echo: hello"
    assert captured == ["echo: hello"]

    recs = read_traces(tmp_path)
    assert len(recs) == 1
    r = recs[0]
    assert r.harness_version == cfg.harness_version()
    assert r.outcome == Outcome.SUCCESS
    assert [d.kind.value for d in r.decisions] == ["router", "supervisor"]


def test_dispatch_validates_raw_dict(tmp_path):
    h = ServiceHandler(trace_dir=tmp_path)
    h.register_handler(SignalType.DIRECT_RESPONSE, lambda sig, ctx: sig.text)
    ctx = h.start_task("s1")
    out = h.dispatch({"type": "direct_response", "text": "hi"}, ctx)
    assert out == "hi"


def test_malformed_signal_bounces(tmp_path):
    h = ServiceHandler(trace_dir=tmp_path)
    ctx = h.start_task("s1")
    out = h.dispatch({"type": "direct_response"}, ctx)  # missing required 'text'
    assert isinstance(out, SchemaError)
    assert out.signal_type == "direct_response"
    # the error is recorded in the trace
    assert any(e.where == "dispatch.validate" for e in ctx.collector.record.errors)


def test_no_handler_returns_schema_error():
    h = ServiceHandler()
    ctx = h.start_task("s1")
    out = h.dispatch(UserMessage(text="x"), ctx)
    assert isinstance(out, SchemaError)
    assert "no handler" in out.message


def test_session_history_persists_across_tasks():
    h = ServiceHandler()
    s = h.get_session("s1")
    s.add_turn("user", "first")
    ctx2 = h.start_task("s1")
    assert ctx2.session.history == [{"role": "user", "text": "first"}]
