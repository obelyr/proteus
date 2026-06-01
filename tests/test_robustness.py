"""E3 acceptance: each failure-mode triggers the right recovery; nothing hangs."""

from __future__ import annotations

import time

from proteus.robustness import (
    FallbackChain,
    FallbackOutcome,
    retry_until_valid,
    run_with_timeout,
    skill_failure_chain,
)
from proteus.signals import DirectResponse, SchemaError


# -- timeout / kill: nothing hangs ----------------------------------------------------------------
def test_timeout_returns_quickly_and_does_not_hang():
    def slow():
        time.sleep(30)  # would hang the test if not bounded
        return "never"

    start = time.perf_counter()
    result = run_with_timeout(slow, seconds=0.2)
    elapsed = time.perf_counter() - start
    assert result.timed_out is True and result.ok is False
    assert elapsed < 2.0  # returned far before the 30s sleep -> nothing hangs


def test_timeout_passes_through_success():
    result = run_with_timeout(lambda: 21 * 2, seconds=5)
    assert result.ok is True and result.value == 42


def test_timeout_captures_error_without_crashing():
    def boom():
        raise RuntimeError("kaboom")

    result = run_with_timeout(boom, seconds=5)
    assert result.ok is False and result.timed_out is False
    assert "kaboom" in result.error


# -- skill-failure fallback chain: retry → rebuild → CUA → ask user --------------------------------
def _ok(out):
    return lambda ctx: FallbackOutcome(ok=True, output=out)


def _fail(ctx):
    return FallbackOutcome(ok=False, detail="nope")


def test_fallback_resolves_at_first_success():
    chain = skill_failure_chain(retry=_fail, rebuild=_ok("rebuilt!"), cua=_ok("cua"), ask_user=_ok("ask"))
    result = chain.run("skill X failed")
    assert result.resolved is True
    assert result.resolving_strategy == "rebuild"
    assert result.output == "rebuilt!"
    # retry was tried and failed before rebuild succeeded; cua/ask never reached
    assert [a.strategy for a in result.attempts] == ["retry", "rebuild"]


def test_fallback_order_is_retry_rebuild_cua_askuser():
    chain = skill_failure_chain(retry=_fail, rebuild=_fail, cua=_fail, ask_user=_ok("escalated to user"))
    result = chain.run("ctx")
    assert chain.order == ["retry", "rebuild", "cua", "ask_user"]
    # everything failed until ask_user (the terminal strategy) resolved
    assert result.resolving_strategy == "ask_user"
    assert [a.strategy for a in result.attempts] == ["retry", "rebuild", "cua", "ask_user"]


def test_fallback_throwing_strategy_is_a_failed_attempt():
    def explode(ctx):
        raise ValueError("strategy blew up")

    chain = FallbackChain([("explode", explode), ("recover", _ok("ok"))])
    result = chain.run("ctx")
    assert result.resolved is True and result.resolving_strategy == "recover"
    assert result.attempts[0].strategy == "explode" and result.attempts[0].ok is False


def test_fallback_all_fail_is_unresolved():
    chain = FallbackChain([("a", _fail), ("b", _fail)])
    result = chain.run("ctx")
    assert result.resolved is False and result.resolving_strategy is None
    assert len(result.attempts) == 2


# -- invalid supervisor signal → schema-correction retry ------------------------------------------
def test_schema_retry_corrects_invalid_signal():
    attempts = []

    def produce(hint):
        attempts.append(hint)
        # first reply is malformed (missing 'type'); once a hint arrives, produce a valid signal
        if hint is None:
            return {"text": "no type field"}
        return DirectResponse(text="now valid").model_dump(mode="json")

    result = retry_until_valid(produce, max_attempts=3)
    assert not isinstance(result, SchemaError)
    assert result.type.value == "direct_response"
    # the producer was re-prompted with a hint on the 2nd attempt
    assert attempts[0] is None and attempts[1] is not None


def test_schema_retry_gives_up_with_last_error():
    def produce(hint):
        return {"garbage": True}  # never valid

    result = retry_until_valid(produce, max_attempts=2)
    assert isinstance(result, SchemaError)
    assert result.hint  # the actionable hint is preserved


# -- subagent timeout integration: a wedged sub-agent is killed + recorded, not hung --------------
def test_subagent_timeout_is_recorded_not_hung(tmp_path):
    from proteus.service_handler import ServiceHandler
    from proteus.subagents import SubAgentPool, SubAgentSpec

    class _WedgedExecutor:
        def run(self, spec, registry):
            time.sleep(30)  # would hang the fan-out without a timeout
            return "never"

    handler = ServiceHandler(trace_dir=tmp_path / "traces")
    pool = SubAgentPool(handler, executor=_WedgedExecutor(), timeout_s=0.2)
    parent = handler.start_task("s1")

    start = time.perf_counter()
    result = pool.spawn(SubAgentSpec(subagent_id="wedged", instructions="stall"), parent, build_id="b1")
    elapsed = time.perf_counter() - start

    assert result.ok is False
    assert "timed out" in (result.error or "")
    assert elapsed < 3.0  # killed well before the 30s sleep -> nothing hangs
