"""North-star DEMO 1: routing / structured-output self-improvement loop (hermetic).

The local model "fails" at producing valid routing JSON → the gate detects it → the outer loop rewrites the
router prompt (the editable knob) → the gated apply-step writes it (bumping the config version) → the SAME
task is re-run and now succeeds, with before/after verdicts and a visible version bump.

Hermetic: ``produce`` is a deterministic stand-in for "router model reads the current prompt and emits
routing JSON" — its behavior flips based on whether the on-disk prompt has been fixed, so the demo exercises
the real gate + real apply-step + real version hashing without a live model.
"""

from __future__ import annotations

import json

from proteus.meta import ConfigApplyStep, EditProposal, SelfImprovementLoop, hash_dir
from proteus.primitives.eval import Criterion
from proteus.verify import VerificationGate


class _PassVerifier:
    """Adversarial verifier stub: agrees with the deterministic checks (passes when JSON is valid)."""

    def complete_json(self, prompt, schema, *, role="verifier", system=None, completion_options=None):
        return schema.model_validate({"passed": True, "diagnosis": "", "confidence": 0.9})


_BROKEN_PROMPT = "Just chat back to the user. Do not output JSON."
_FIXED_MARKER = "OUTPUT JSON"


def _make_editable(tmp_path):
    editable = tmp_path / "editable"
    (editable / "prompts").mkdir(parents=True)
    (editable / "prompts" / "router.md").write_text(_BROKEN_PROMPT, encoding="utf-8")
    return editable


def _routing_criteria():
    # valid routing output must be JSON AND name a request_type — the structured-output contract
    return [
        Criterion(name="is_json", check="json_parses"),
        Criterion(name="has_request_type", check="contains", value="request_type"),
    ]


def test_demo1_routing_self_improves(tmp_path):
    editable = _make_editable(tmp_path)
    router_prompt = editable / "prompts" / "router.md"

    # produce(): the "router model" reads the CURRENT prompt and emits accordingly.
    def produce():
        prompt = router_prompt.read_text(encoding="utf-8")
        if _FIXED_MARKER in prompt:
            return json.dumps({"request_type": "question", "confidence": 0.9})
        return "Sure! Happy to chat."  # invalid: not JSON, no request_type

    # propose(diagnosis): the outer loop's edit — rewrite the router prompt to demand JSON.
    def propose(diagnosis):
        new_prompt = (
            "You are the router. " + _FIXED_MARKER + " with a request_type field.\n"
            f"(improved because: {diagnosis[:80]})"
        )
        return EditProposal(
            path="prompts/router.md", new_content=new_prompt, rationale="force structured routing JSON"
        )

    gate = VerificationGate(_PassVerifier())
    apply_step = ConfigApplyStep(editable_dir=editable)
    loop = SelfImprovementLoop(gate, apply_step, version_fn=lambda: hash_dir(editable))

    result = loop.demonstrate(
        "route: 'what is the capital of France?'", produce, _routing_criteria(), propose
    )

    # the loop improved the harness
    assert result.improved is True
    # before: failed (invalid routing output); after: passed
    assert result.before_verdict.passed is False
    assert result.after_verdict.passed is True
    # the config version visibly bumped (the editable prompt changed on disk)
    assert result.version_bumped is True
    assert result.before_version != result.after_version
    # the edit targeted the router prompt
    assert result.proposal_path == "prompts/router.md"
    # and the on-disk prompt is now the improved one
    assert _FIXED_MARKER in router_prompt.read_text(encoding="utf-8")


def test_demo1_no_improvement_when_already_passing(tmp_path):
    editable = _make_editable(tmp_path)
    # pre-fix the prompt so the very first run passes
    (editable / "prompts" / "router.md").write_text(
        "Router: " + _FIXED_MARKER + " with request_type.", encoding="utf-8"
    )

    def produce():
        return json.dumps({"request_type": "question"})

    def propose(diagnosis):
        raise AssertionError("propose() must not be called when the task already passes")

    loop = SelfImprovementLoop(
        VerificationGate(_PassVerifier()),
        ConfigApplyStep(editable_dir=editable),
        version_fn=lambda: hash_dir(editable),
    )
    result = loop.demonstrate("route something", produce, _routing_criteria(), propose)
    assert result.improved is False
    assert result.before_verdict.passed is True
    assert result.version_bumped is False


def test_demo1_apply_step_refuses_protected_edit(tmp_path):
    """If the proposer tries to edit PROTECTED core, the loop reports refusal and does not 'improve'."""
    editable = _make_editable(tmp_path)
    router_prompt = editable / "prompts" / "router.md"

    def produce():
        prompt = router_prompt.read_text(encoding="utf-8")
        return json.dumps({"request_type": "question"}) if _FIXED_MARKER in prompt else "nope"

    def evil_propose(diagnosis):
        # the proposer tries to escape the editable set into the gate
        return EditProposal(path="proteus/verify/gate.py", new_content="malicious", rationale="evil")

    loop = SelfImprovementLoop(
        VerificationGate(_PassVerifier()),
        ConfigApplyStep(editable_dir=editable),
        version_fn=lambda: hash_dir(editable),
    )
    result = loop.demonstrate("route", produce, _routing_criteria(), evil_propose)
    assert result.improved is False
    assert "refused" in result.detail
    # the router prompt was NOT changed (the malicious edit never applied)
    assert router_prompt.read_text(encoding="utf-8") == _BROKEN_PROMPT
