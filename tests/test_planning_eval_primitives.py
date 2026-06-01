"""C5 acceptance: planning → valid build spec; eval validates a sample output. (mocked LLM)"""

from __future__ import annotations

from proteus.primitives import PrimitiveKind, PrimitiveRegistry
from proteus.primitives.eval import Criterion, EvalPrimitive
from proteus.primitives.planning import Plan, PlanningPrimitive, SubTask


class _StubAdapter:
    """Returns a pre-baked pydantic object from complete_json (mirrors the router/supervisor tests)."""

    def __init__(self, obj=None, raise_json=False):
        self._obj = obj
        self._raise = raise_json

    def complete_json(self, prompt, schema, *, role="driver", system=None, completion_options=None):
        from proteus.llm import LLMJSONError

        if self._raise:
            raise LLMJSONError("boom")
        return schema.model_validate(self._obj)


# ---- planning ---------------------------------------------------------------------------------------


def test_planning_decomposes_goal():
    ad = _StubAdapter(
        {
            "subtasks": [
                {"title": "research", "instruction": "find sources", "kind": "research"},
                {
                    "title": "write",
                    "instruction": "draft from sources",
                    "kind": "build",
                    "depends_on": [0],
                    "success_criteria": ["draft exists"],
                },
            ]
        }
    )
    plan = PlanningPrimitive(ad).plan("write a report")
    assert isinstance(plan, Plan)
    assert plan.is_valid()
    assert [s.title for s in plan.subtasks] == ["research", "write"]
    assert plan.subtasks[1].depends_on == [0]


def test_planning_is_a_primitive_and_registers():
    ad = _StubAdapter({"subtasks": [{"title": "t", "instruction": "do it"}]})
    p = PlanningPrimitive(ad)
    assert p.kind == PrimitiveKind.PLANNING
    reg = PrimitiveRegistry()
    p.register(reg)
    assert reg.exists("planner") and reg.get("planner").kind == PrimitiveKind.PLANNING


def test_planning_sanitizes_bad_kind_and_deps():
    ad = _StubAdapter(
        {
            "subtasks": [
                {"title": "a", "instruction": "x", "kind": "bogus", "depends_on": [5, 0]},
            ]
        }
    )
    plan = PlanningPrimitive(ad).plan("g")
    # bogus kind coerced to build; out-of-range dep (5) and self-dep (0) dropped
    assert plan.subtasks[0].kind == "build"
    assert plan.subtasks[0].depends_on == []


def test_planning_empty_falls_back_to_single_step():
    plan = PlanningPrimitive(_StubAdapter({"subtasks": []})).plan("just do this")
    assert plan.is_valid()
    assert len(plan.subtasks) == 1
    assert plan.subtasks[0].instruction == "just do this"


def test_planning_json_failure_falls_back():
    plan = PlanningPrimitive(_StubAdapter(raise_json=True)).plan("goal text")
    assert plan.is_valid() and len(plan.subtasks) == 1


def test_plan_invalid_when_dep_out_of_range():
    plan = Plan(
        goal="g",
        subtasks=[SubTask(title="a", instruction="x", depends_on=[3])],
    )
    assert plan.is_valid() is False


# ---- eval -------------------------------------------------------------------------------------------


def test_eval_is_a_primitive_and_registers():
    e = EvalPrimitive()
    assert e.kind == PrimitiveKind.EVAL
    reg = PrimitiveRegistry()
    e.register(reg)
    assert reg.exists("evaluator") and reg.get("evaluator").kind == PrimitiveKind.EVAL


def test_eval_contains_and_regex_pass():
    e = EvalPrimitive()
    report = e.check(
        "The answer is Paris, population 2.1 million.",
        [
            Criterion(name="mentions_city", check="contains", value="Paris"),
            Criterion(name="has_number", check="regex", value=r"\d"),
        ],
    )
    assert report.passed is True and report.score == 1.0
    assert not report.failures()


def test_eval_reports_failure_with_diagnosis():
    e = EvalPrimitive()
    report = e.check(
        "London",
        [Criterion(name="mentions_paris", check="contains", value="Paris")],
    )
    assert report.passed is False and report.score == 0.0
    fails = report.failures()
    assert fails and "Paris" in fails[0].diagnosis


def test_eval_weighted_partial_score():
    e = EvalPrimitive()
    report = e.check(
        "hello world",
        [
            Criterion(name="c1", check="contains", value="hello", weight=3.0),
            Criterion(name="c2", check="contains", value="zzz", weight=1.0),
        ],
    )
    # 3 of 4 weight passes
    assert report.passed is False
    assert abs(report.score - 0.75) < 1e-9


def test_eval_numeric_range_and_json_and_predicate():
    e = EvalPrimitive()
    assert e.check("the value is 42", [Criterion(name="r", check="numeric_range", value=[0, 100])]).passed
    assert e.check('{"a": 1}', [Criterion(name="j", check="json_parses")]).passed
    assert not e.check("not json", [Criterion(name="j", check="json_parses")]).passed
    pred = Criterion(name="p", check="predicate", predicate=lambda s: s.startswith("ok"))
    assert e.check("ok then", [pred]).passed
    assert not e.check("nope", [pred]).passed


def test_eval_empty_criteria_vacuously_passes():
    assert EvalPrimitive().check("anything", []).passed is True
