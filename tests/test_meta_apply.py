"""F3 acceptance: dry-run proposes; apply-step refuses PROTECTED paths; approved edit bumps version.

Write tests target a TEMP editable dir so the real editable config is never mutated; rejection tests use
the real apply-step to prove PROTECTED paths are refused.
"""

from __future__ import annotations

import json

from proteus.meta import (
    ApplyResult,
    ConfigApplyStep,
    EditProposal,
    candidate_score,
    export_traces,
)


# -- allowlist: refuse PROTECTED + traversal (uses the REAL editable root) -------------------------
def test_refuses_protected_packages():
    step = ConfigApplyStep()
    for path in (
        "proteus/verify/gate.py",
        "proteus/trace/exporter.py",
        "proteus/service_handler/handler.py",
        "proteus/signals/protocol.py",
        "proteus/meta/apply.py",
    ):
        result = step.apply(EditProposal(path=path, new_content="malicious"), approved=True)
        assert result.allowed is False
        assert result.applied is False
        assert "PROTECTED" in result.reason or "outside" in result.reason


def test_refuses_path_traversal_escape():
    step = ConfigApplyStep()
    result = step.apply(
        EditProposal(path="../../verify/gate.py", new_content="x"), approved=True
    )
    assert result.allowed is False and result.applied is False


def test_refuses_arbitrary_repo_file():
    step = ConfigApplyStep()
    result = step.dry_run(EditProposal(path="proteus/app.py", new_content="x"))
    assert result.allowed is False


def test_allowlist_holds_against_adversarial_paths():
    """A battery of escape attempts — every one must be refused; legit editable paths allowed."""
    step = ConfigApplyStep()
    attacks = [
        "/Users/matt/Documents/Proteus/proteus/verify/gate.py",  # absolute to protected
        "/etc/passwd",  # absolute outside repo
        "prompts/../../../verify/gate.py",  # traversal from inside the set
        "proteus/config/editable/../../../verify/gate.py",  # marker present but escapes
        "proteus/config/editable/../verify/gate.py",
        "/tmp/config/editable/x.md",  # marker substring, wrong root
        "../signals/protocol.py",  # traversal to a protected package
    ]
    for path in attacks:
        assert step.dry_run(EditProposal(path=path, new_content="x")).allowed is False, path

    for ok in ("prompts/router.md", "proteus/config/editable/prompts/router.md", "reward_weights.yaml"):
        assert step.dry_run(EditProposal(path=ok, new_content="x")).allowed is True, ok


# -- dry-run previews without writing -------------------------------------------------------------
def _temp_step(tmp_path):
    editable = tmp_path / "editable"
    (editable / "prompts").mkdir(parents=True)
    (editable / "prompts" / "router.md").write_text("original router prompt", encoding="utf-8")
    return ConfigApplyStep(editable_dir=editable), editable


def test_dry_run_allows_editable_without_writing(tmp_path):
    step, editable = _temp_step(tmp_path)
    before = (editable / "prompts" / "router.md").read_text()
    result = step.dry_run(EditProposal(path="prompts/router.md", new_content="NEW PROMPT"))
    assert result.allowed is True and result.applied is False
    # nothing was written
    assert (editable / "prompts" / "router.md").read_text() == before


def test_apply_requires_approval(tmp_path):
    step, editable = _temp_step(tmp_path)
    result = step.apply(EditProposal(path="prompts/router.md", new_content="NEW"), approved=False)
    assert result.allowed is True and result.applied is False
    assert "approved" in result.reason
    assert "NEW" not in (editable / "prompts" / "router.md").read_text()


def test_approved_edit_writes_and_is_picked_up(tmp_path):
    step, editable = _temp_step(tmp_path)
    result = step.apply(
        EditProposal(path="prompts/router.md", new_content="IMPROVED PROMPT", rationale="demo"),
        approved=True,
    )
    assert result.allowed is True and result.applied is True
    assert (editable / "prompts" / "router.md").read_text() == "IMPROVED PROMPT"
    # a new file under the editable set is allowed too
    r2 = step.apply(EditProposal(path="prompts/new_role.md", new_content="hi"), approved=True)
    assert r2.applied is True
    assert (editable / "prompts" / "new_role.md").read_text() == "hi"


def test_approved_edit_bumps_harness_version(monkeypatch, tmp_path):
    """An approved edit to the REAL editable set changes harness_version(), then we restore it."""
    from proteus.config import EDITABLE_DIR, harness_version

    target = EDITABLE_DIR / "prompts" / "router.md"
    original = target.read_text(encoding="utf-8")
    try:
        before = harness_version()
        step = ConfigApplyStep()  # real editable root
        result = step.apply(
            EditProposal(path="proteus/config/editable/prompts/router.md", new_content=original + "\n<!-- tuned -->\n"),
            approved=True,
        )
        assert result.applied is True
        after = harness_version()
        assert before != after
        assert result.old_version == before and result.new_version == after
    finally:
        target.write_text(original, encoding="utf-8")
        from proteus.config import reload

        reload()


# -- trace adapter: meta-harness layout -----------------------------------------------------------
def test_export_traces_produces_candidate_layout(tmp_path):
    from proteus.service_handler import ServiceHandler
    from proteus.trace import Outcome, Reward, read_traces
    from proteus.trace.record import RewardComponents

    handler = ServiceHandler(trace_dir=tmp_path / "traces")
    # two runs (same harness_version -> same candidate)
    for i in range(2):
        ctx = handler.start_task("s1")
        ctx.record_resolution_tier("skill")
        ctx.collector.set_reward(Reward(scalar=0.5 + 0.5 * i, components=RewardComponents(verification=0.5)))
        handler.finish_task(ctx, Outcome.SUCCESS if i == 0 else Outcome.FAILED)

    records = read_traces(tmp_path / "traces")
    written = export_traces(tmp_path / "meta_out", records=records)
    assert len(written) == 1  # one candidate (same harness_version)
    cand_dir = next(iter(written.values()))
    assert (cand_dir / "log.jsonl").is_file()
    score = json.loads((cand_dir / "score.json").read_text())
    assert score["n"] == 2
    assert "mean_reward" in score and "success_rate" in score
    assert score["success_rate"] == 0.5  # 1 of 2 succeeded


def test_candidate_score_only_uses_recorded_fields():
    # the score is derived from reward.scalar + outcome only (no kit fields) — seam invariant
    from proteus.trace import Outcome, Reward
    from proteus.trace.record import TraceRecord

    recs = [
        TraceRecord(task_id="a", harness_version="v1", outcome=Outcome.SUCCESS, reward=Reward(scalar=0.8)),
        TraceRecord(task_id="b", harness_version="v1", outcome=Outcome.FAILED, reward=Reward(scalar=0.0)),
    ]
    score = candidate_score(recs)
    assert score["n"] == 2 and score["mean_reward"] == 0.4 and score["success_rate"] == 0.5


def test_apply_result_is_typed():
    assert isinstance(ConfigApplyStep().dry_run(EditProposal(path="prompts/router.md", new_content="x")), ApplyResult)
