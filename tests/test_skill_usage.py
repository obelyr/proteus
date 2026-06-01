"""D3 acceptance: a hand-seeded skill solves a matching message end-to-end (mocked LLM)."""

from __future__ import annotations

from proteus.app import ProteusApp
from proteus.primitives import PrimitiveRegistry
from proteus.primitives.tools import ToolPrimitive
from proteus.signals import RouterResponse
from proteus.skills import (
    DisclosureLevel,
    SkillExecutor,
    SkillFrontmatter,
    SkillsLibrary,
    SkillUsageSpec,
)
from proteus.supervisor import Supervisor
from pydantic import BaseModel


# -- shared stubs ---------------------------------------------------------------------------------
class _TextAdapter:
    """complete() returns a fixed string; complete_json() returns a pre-baked object."""

    def __init__(self, text="EXECUTED", json_obj=None, raise_json=False):
        self._text = text
        self._json = json_obj
        self._raise = raise_json

    def complete(self, prompt, *, role="driver", system=None, completion_options=None):
        return self._text

    def complete_json(self, prompt, schema, *, role="driver", system=None, completion_options=None):
        from proteus.llm import LLMJSONError

        if self._raise:
            raise LLMJSONError("boom")
        return schema.model_validate(self._json)


class _AddInput(BaseModel):
    a: int
    b: int


def _seed_library(tmp_path) -> SkillsLibrary:
    class FakeEmbedder:
        name = "fake"
        dim = 8

        def embed(self, texts):
            out = []
            for t in texts:
                v = [0.0] * 8
                for i, ch in enumerate(t.lower()):
                    if ch.isalpha():
                        v[(ord(ch) - 97) % 8] += 1.0
                n = sum(x * x for x in v) ** 0.5 or 1.0
                out.append([x / n for x in v])
            return out

    lib = SkillsLibrary(FakeEmbedder(), library_dir=tmp_path / "skills", db_path=":memory:")
    lib.register(
        SkillFrontmatter(name="greeter", description="Greet a person warmly by their name"),
        "# Greeter\n\nGreet the user by name with a friendly tone.\n",
    )
    return lib


# -- executor -------------------------------------------------------------------------------------
def test_executor_runs_skill_body(tmp_path):
    lib = _seed_library(tmp_path)
    skill = lib.get("greeter", level=DisclosureLevel.L2_BODY)
    ex = SkillExecutor(_TextAdapter(text="Hello, Sam!"))
    result = ex.execute(skill, "say hi to Sam")
    assert result.ok is True
    assert result.skill_name == "greeter"
    assert result.text == "Hello, Sam!"


def test_executor_requires_l2(tmp_path):
    import pytest

    lib = _seed_library(tmp_path)
    l1 = lib.get("greeter", level=DisclosureLevel.L1_DESCRIPTION)
    with pytest.raises(ValueError):
        SkillExecutor(_TextAdapter()).execute(l1, "hi")


def test_executor_lists_target_primitives(tmp_path):
    lib = _seed_library(tmp_path)
    skill = lib.get("greeter", level=DisclosureLevel.L2_BODY)
    reg = PrimitiveRegistry()
    reg.register(ToolPrimitive("adder", "adds ints", _AddInput, lambda a, b: {"sum": a + b}))
    captured = {}

    class _CapAdapter(_TextAdapter):
        def complete(self, prompt, *, role="driver", system=None, completion_options=None):
            captured["system"] = system
            return "ok"

    ex = SkillExecutor(_CapAdapter(), registry=reg)
    ex.execute(skill, "go", SkillUsageSpec(skill_name="greeter", target_primitives=["adder"]))
    assert "adder" in captured["system"]


def test_executor_model_failure_is_not_ok(tmp_path):
    lib = _seed_library(tmp_path)
    skill = lib.get("greeter", level=DisclosureLevel.L2_BODY)

    class _BoomAdapter(_TextAdapter):
        def complete(self, prompt, *, role="driver", system=None, completion_options=None):
            raise RuntimeError("model down")

    result = SkillExecutor(_BoomAdapter()).execute(skill, "hi")
    assert result.ok is False and "failed" in result.text


# -- supervisor skill_usage branch ----------------------------------------------------------------
def _payload(skill_matches):
    return assemble_payload_helper("greet bob", skill_matches)


def assemble_payload_helper(text, skill_matches):
    from proteus.context import assemble_payload

    rr = RouterResponse(request_type="build", confidence=0.8, involves_skill=True, skill_name="greeter")
    return assemble_payload(text, rr, _Sess(), harness_version="sha256:test", skill_matches=skill_matches)


class _Sess:
    history: list = []


def test_supervisor_proposes_skill_usage_for_match():
    sup = Supervisor(
        _TextAdapter(json_obj={"solution_type": "skill_usage", "skill_name": "greeter"})
    )
    resp = sup.decide(_payload(["greeter"]))
    assert resp.solution_type == "skill_usage"
    assert resp.spec["skill_name"] == "greeter"


def test_supervisor_rejects_unmatched_skill():
    # model names a skill that isn't in the matches -> fall back to direct_response, not a bad dispatch
    sup = Supervisor(
        _TextAdapter(json_obj={"solution_type": "skill_usage", "skill_name": "ghost"})
    )
    resp = sup.decide(_payload(["greeter"]))
    assert resp.solution_type == "direct_response"


# -- full app path --------------------------------------------------------------------------------
def test_app_skill_usage_end_to_end(tmp_path):
    lib = _seed_library(tmp_path)

    router = _FixedRouter()
    supervisor = Supervisor(
        _TextAdapter(json_obj={"solution_type": "skill_usage", "skill_name": "greeter"})
    )
    executor = SkillExecutor(_TextAdapter(text="Hi Bob! Great to meet you."))
    app = ProteusApp(
        router=router,
        supervisor=supervisor,
        skills=lib,
        skill_executor=executor,
        trace_dir=tmp_path / "traces",
    )

    result = app.handle("greet Bob", session_id="s1")
    assert result.solution_type == "skill_usage"
    assert "Bob" in result.text
    # usage was recorded in the sidecar
    sk = lib.get("greeter", level=DisclosureLevel.L1_DESCRIPTION)
    assert sk is not None and sk.meta.usage_count == 1


class _FixedRouter:
    def route(self, text, *, session_id=None):
        return RouterResponse(
            session_id=session_id,
            request_type="build",
            confidence=0.9,
            involves_skill=True,
            skill_name="greeter",
        )


def test_app_skill_usage_survives_usage_record_race(tmp_path):
    """If the skill vanishes between execution and record_usage (KeyError), the turn still succeeds."""
    lib = _seed_library(tmp_path)

    def _boom(name, *, success):
        raise KeyError(name)

    lib.record_usage = _boom  # simulate the skill disappearing mid-turn

    app = ProteusApp(
        router=_FixedRouter(),
        supervisor=Supervisor(
            _TextAdapter(json_obj={"solution_type": "skill_usage", "skill_name": "greeter"})
        ),
        skills=lib,
        skill_executor=SkillExecutor(_TextAdapter(text="Hi there!")),
        trace_dir=tmp_path / "traces",
    )
    result = app.handle("greet Bob", session_id="race")
    assert result.solution_type == "skill_usage"
    assert "Hi there!" in result.text
