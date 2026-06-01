"""Trace adapter — map Proteus TraceRecords into the meta-harness's file layout.

The outer-loop optimizer (meta-harness) reads, per candidate configuration: the editable harness source it
may rewrite, a numeric **score** on a search set, and **raw traces as files** it can grep/cat. This adapter
maps Proteus's ``TraceRecord[]`` → that layout:

  <out>/
    candidates/<harness_version>/
        log.jsonl        # the raw traces for runs under this candidate config (one JSON object per line)
        score.json       # { harness_version, n, mean_reward, success_rate } — the candidate's search-set score

Grouping by ``harness_version`` is exactly the attribution the optimizer needs: each candidate is one config
version, and its score is aggregated from the reward of every traced run that used it. The score is derived
**only** from recorded fields (reward scalar + outcome) — no kit fields — honoring the seam invariant.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from proteus.trace import read_traces
from proteus.trace.record import Outcome, TraceRecord


def candidate_score(records: list[TraceRecord]) -> dict:
    """Aggregate a candidate config's score from its runs (mean reward + success rate)."""
    n = len(records)
    rewards = [r.reward.scalar for r in records if r.reward is not None]
    successes = sum(1 for r in records if r.outcome is Outcome.SUCCESS)
    mean_reward = sum(rewards) / len(rewards) if rewards else 0.0
    return {
        "n": n,
        "n_rewarded": len(rewards),
        "mean_reward": round(mean_reward, 4),
        "success_rate": round(successes / n, 4) if n else 0.0,
    }


def export_traces(
    out_dir: Path | str,
    *,
    trace_dir: Path | str | None = None,
    records: list[TraceRecord] | None = None,
) -> dict[str, Path]:
    """Write the meta-harness layout from traces. Returns ``{harness_version: candidate_dir}``.

    Provide either ``records`` directly or a ``trace_dir`` to read them from. Idempotent: rewrites the
    candidate dirs from the current trace set.
    """
    if records is None:
        if trace_dir is None:
            raise ValueError("provide either records or trace_dir")
        records = read_traces(trace_dir)

    by_candidate: dict[str, list[TraceRecord]] = defaultdict(list)
    for rec in records:
        by_candidate[rec.harness_version].append(rec)

    out = Path(out_dir)
    written: dict[str, Path] = {}
    for version, recs in by_candidate.items():
        cand_dir = out / "candidates" / _safe(version)
        cand_dir.mkdir(parents=True, exist_ok=True)

        log = cand_dir / "log.jsonl"
        with log.open("w", encoding="utf-8") as f:
            for rec in recs:
                f.write(rec.model_dump_json() + "\n")

        score = {"harness_version": version, **candidate_score(recs)}
        (cand_dir / "score.json").write_text(json.dumps(score, indent=2), encoding="utf-8")
        written[version] = cand_dir
    return written


def _safe(version: str) -> str:
    """Filesystem-safe candidate dir name from a harness_version like ``sha256:abc123``."""
    return version.replace(":", "_").replace("/", "_")
