"""North-star DEMO 2: task-decomposition self-improvement loop (hermetic).

A bad sub-task plan fails the gate → the outer loop improves the decomposition prompt (the editable knob,
``planning.md``) → the gated apply-step writes it (version bump) → the SAME goal is re-planned and now
produces a well-formed decomposition that passes.

Hermetic: ``produce`` stands in for "planner reads the current planning prompt and emits a plan as JSON";
its output flips from a degenerate single-step plan to a properly ordered multi-step decomposition once the
on-disk prompt has been improved.
"""

from __future__ import annotations

import json

from proteus.meta import ConfigApplyStep, EditProposal, SelfImprovementLoop, hash_dir
from proteus.primitives.eval import Criterion
from proteus.verify import VerificationGate


class _PassVerifier:
    def complete_json(self, prompt, schema, *, role="verifier", system=None, completion_options=None):
        return schema.model_validate({"passed": True, "diagnosis": "", "confidence": 0.9})


_WEAK_PROMPT = "Restate the goal as one step."
_IMPROVED_MARKER = "DECOMPOSE INTO ORDERED SUBTASKS"


def _make_editable(tmp_path):
    editable = tmp_path / "editable"
    (editable / "prompts").mkdir(parents=True)
    (editable / "prompts" / "planning.md").write_text(_WEAK_PROMPT, encoding="utf-8")
    return editable


def _decomposition_criteria():
    # a good decomposition is valid JSON, has multiple subtasks, and expresses an ordering dependency
    return [
        Criterion(name="is_json", check="json_parses"),
        Criterion(name="has_subtasks", check="contains", value="subtasks"),
        Criterion(name="multi_step", check="regex", value=r'"depends_on"\s*:\s*\[\s*\d'),
    ]


def _bad_plan():
    # degenerate: a single step, no dependencies -> fails multi_step
    return json.dumps({"subtasks": [{"title": "do it", "instruction": "do the whole goal", "depends_on": []}]})


def _good_plan():
    return json.dumps(
        {
            "subtasks": [
                {"title": "research", "instruction": "gather sources", "depends_on": []},
                {"title": "draft", "instruction": "write from sources", "depends_on": [0]},
                {"title": "review", "instruction": "check the draft", "depends_on": [1]},
            ]
        }
    )


def test_demo2_decomposition_self_improves(tmp_path):
    editable = _make_editable(tmp_path)
    planning_prompt = editable / "prompts" / "planning.md"

    def produce():
        prompt = planning_prompt.read_text(encoding="utf-8")
        return _good_plan() if _IMPROVED_MARKER in prompt else _bad_plan()

    def propose(diagnosis):
        new_prompt = (
            _IMPROVED_MARKER + " with explicit depends_on ordering; prefer 2-4 steps.\n"
            f"(improved because: {diagnosis[:80]})"
        )
        return EditProposal(
            path="prompts/planning.md", new_content=new_prompt, rationale="force real decomposition"
        )

    loop = SelfImprovementLoop(
        VerificationGate(_PassVerifier()),
        ConfigApplyStep(editable_dir=editable),
        version_fn=lambda: hash_dir(editable),
    )
    result = loop.demonstrate("decompose: 'write a research report'", produce, _decomposition_criteria(), propose)

    assert result.improved is True
    assert result.before_verdict.passed is False  # the single-step plan failed multi_step
    assert result.after_verdict.passed is True  # the ordered plan passes
    assert result.version_bumped is True
    assert result.proposal_path == "prompts/planning.md"
    assert _IMPROVED_MARKER in planning_prompt.read_text(encoding="utf-8")


def test_demo2_before_plan_is_genuinely_bad():
    """Sanity: the bad plan fails specifically the multi-step criterion (not a JSON technicality)."""
    from proteus.primitives.eval import EvalPrimitive

    report = EvalPrimitive().check(_bad_plan(), _decomposition_criteria())
    assert report.passed is False
    failed = {r.name for r in report.failures()}
    assert "multi_step" in failed
    # the good plan passes every criterion
    assert EvalPrimitive().check(_good_plan(), _decomposition_criteria()).passed is True
