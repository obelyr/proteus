"""Self-improvement loop — the engine behind the north-star demos.

One demonstrable loop: run a task → the gate **detects** a failure → a **proposer** edits the editable
config → the gated **apply-step** writes it (bumping ``harness_version``) → the SAME task is re-run and now
**succeeds**, with before/after traces showing the version bump. This is the outer-loop wiring that ties the
adversarial gate (D6) to the gated apply-step (F3); it is deliberately *proposer-injectable* so it runs
hermetically now (a deterministic proposer) and with an LLM/meta-harness proposer later.

The ``produce`` callable reads whatever editable config the task depends on (e.g. a router/planner prompt),
so once the apply-step edits that file on disk, re-calling ``produce`` yields the improved output. The loop
records both runs as real traces (reward written by the gate), so the optimizer — and a human — can see the
before/after and the ``harness_version`` change that caused it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from proteus.config import harness_version as _global_harness_version
from proteus.meta.apply import ConfigApplyStep, EditProposal
from proteus.primitives.eval import Criterion
from proteus.verify import VerificationGate, Verdict

# produce() returns the task output under the CURRENT config; propose(diagnosis) returns the edit to try.
ProduceFn = Callable[[], str]
ProposeFn = Callable[[str], EditProposal]
VersionFn = Callable[[], str]


class DemoResult(BaseModel):
    """The full before/after record of one self-improvement demonstration."""

    model_config = ConfigDict(extra="forbid")
    task: str
    improved: bool
    before_version: str
    after_version: str
    version_bumped: bool
    before_verdict: Verdict
    after_verdict: Verdict
    proposal_path: str
    proposal_rationale: str = ""
    detail: str = ""
    attempts: int = 1  # how many propose→apply→re-run cycles it took to pass


class SelfImprovementLoop:
    """Runs the gate, applies a proposed config edit, and re-runs — proving the loop end-to-end."""

    def __init__(
        self,
        gate: VerificationGate,
        apply_step: ConfigApplyStep,
        *,
        version_fn: VersionFn = _global_harness_version,
    ) -> None:
        self._gate = gate
        self._apply = apply_step
        self._version = version_fn

    def demonstrate(
        self,
        task: str,
        produce: ProduceFn,
        criteria: list[Criterion],
        propose: ProposeFn,
        *,
        max_rounds: int = 3,
    ) -> DemoResult:
        """Run task (expect fail) → propose+apply edits (≤max_rounds) → re-run until it passes.

        Returns a ``DemoResult`` with the before/after verdicts and the ``harness_version`` bump. If the
        first run already passes, returns immediately with ``improved=False`` (nothing to improve).
        """
        before_version = self._version()
        before = self._gate.verify(task, produce(), criteria)
        if before.passed:
            return DemoResult(
                task=task,
                improved=False,
                before_version=before_version,
                after_version=before_version,
                version_bumped=False,
                before_verdict=before,
                after_verdict=before,
                proposal_path="",
                detail="task already passed; no improvement needed",
                attempts=0,
            )

        last_verdict = before
        last_proposal: EditProposal | None = None
        for attempt in range(1, max_rounds + 1):
            proposal = propose(last_verdict.diagnosis)
            last_proposal = proposal
            apply_result = self._apply.apply(proposal, approved=True)
            if not apply_result.applied:
                return DemoResult(
                    task=task,
                    improved=False,
                    before_version=before_version,
                    after_version=self._version(),
                    version_bumped=False,
                    before_verdict=before,
                    after_verdict=last_verdict,
                    proposal_path=proposal.path,
                    proposal_rationale=proposal.rationale,
                    detail=f"apply-step refused the proposal: {apply_result.reason}",
                    attempts=attempt,
                )

            after_verdict = self._gate.verify(task, produce(), criteria)
            if after_verdict.passed:
                after_version = self._version()
                return DemoResult(
                    task=task,
                    improved=True,
                    before_version=before_version,
                    after_version=after_version,
                    version_bumped=before_version != after_version,
                    before_verdict=before,
                    after_verdict=after_verdict,
                    proposal_path=proposal.path,
                    proposal_rationale=proposal.rationale,
                    detail="task passed after applying the proposed edit",
                    attempts=attempt,
                )
            last_verdict = after_verdict

        after_version = self._version()
        return DemoResult(
            task=task,
            improved=False,
            before_version=before_version,
            after_version=after_version,
            version_bumped=before_version != after_version,
            before_verdict=before,
            after_verdict=last_verdict,
            proposal_path=last_proposal.path if last_proposal else "",
            proposal_rationale=last_proposal.rationale if last_proposal else "",
            detail=f"still failing after {max_rounds} improvement rounds",
            attempts=max_rounds,
        )


def hash_dir(directory: Path | str) -> str:
    """Content hash over a config directory — the temp-dir analogue of ``harness_version`` for tests/loops.

    Same scheme as ``proteus.config.harness_version`` (relative path + bytes, sorted) but over an arbitrary
    directory, so a hermetic demo can version a temp editable set without touching the global config.
    """
    root = Path(directory)
    h = hashlib.sha256()
    files = sorted(
        (p for p in root.rglob("*") if p.is_file() and not p.name.startswith(".")),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    for path in files:
        h.update(path.relative_to(root).as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return f"sha256:{h.hexdigest()[:12]}"
