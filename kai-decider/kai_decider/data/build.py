"""Builds dataset v1: every family, splits, dedup, balance, lock.

    python -m kai_decider.data.build --out out/v1 [--synth out/synth] [--seed 0]

Writes train.jsonl, calib.jsonl, test.jsonl, lock.json and stats.json. The same output serves every print; only
the export to a trainer's format (export.py) knows about a model.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from datasets import load_dataset

from ..schema import Row, stable_int
from . import policy, public_typed, routing, tool_gating
from .common import read_rows, write_rows
from .split import NearDupIndex, assign, balance, drop_train_overlap, sample_eval, write_lock

TRAIN_CAP = {"tool_gating": 24000, "policy_verdict": 24000, "policy_severity": 6000, "routing": 20000, "typed": 24000, "typed_public": 30000}
TEST_CAP = {"tool_gating": 1500, "policy_verdict": 1500, "policy_severity": 600, "routing": 1500, "typed": 1000, "typed_public": 600}
CALIB_CAP = {"tool_gating": 400, "policy_verdict": 400, "policy_severity": 200, "routing": 400, "typed": 300, "typed_public": 200}


def heldout_tool(name: str) -> bool:
    return stable_int("heldout-tool", name) % 10 == 0


def collect(seed: int, synth_dir: Path | None, public_typed_dir: Path | None = None) -> list[Row]:
    rows: list[Row] = []

    xlam = load_dataset("Salesforce/xlam-function-calling-60k", split="train")
    for r in tool_gating.build(xlam, seed=seed):
        if heldout_tool(r.meta["gold_tool"]):
            r.meta["force_split"] = "test"
            r.meta["unseen_tool"] = True
        elif any(heldout_tool(t) for t in r.meta["tools"]):
            continue  # a held-out tool must not be seen in training, not even as a distractor
        rows.append(r)

    rows += list(policy.dynabench(load_dataset("tomg-group-umd/DynaBench", "DynaBenchTrain", split="train"), "train",
                                  max_rows=30000, seed=seed))
    rows += list(policy.dynabench(load_dataset("tomg-group-umd/DynaBench", "DynaBench", split="test"), "test", seed=seed))
    aegis = load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0")
    rows += list(policy.aegis(aegis["train"], "train", seed=seed))
    rows += list(policy.aegis(aegis["test"], "test", seed=seed))
    verdicts, severities = policy.measuring_hate_speech(load_dataset("ucberkeley-dlab/measuring-hate-speech",
                                                                     split="train"), seed=seed)
    rows += verdicts + severities
    rows += list(policy.civil_comments(load_dataset("google/civil_comments", split="train", streaming=True),
                                       max_rows=16000, seed=seed))

    b77 = load_dataset("PolyAI/banking77")
    rows += list(routing.banking77(b77["train"], "train", seed=seed))
    rows += list(routing.banking77(b77["test"], "test", seed=seed))
    clinc = load_dataset("clinc/clinc_oos", "plus")
    rows += list(routing.clinc(clinc["train"], "train", seed=seed))
    rows += list(routing.clinc(clinc["test"], "test", seed=seed))

    if public_typed_dir and public_typed_dir.exists():
        rows += public_typed.rows(public_typed_dir, seed=seed)

    if synth_dir and synth_dir.exists():
        for p in sorted(q for q in synth_dir.glob("*.jsonl") if not q.name.startswith("._")):
            rows += read_rows(p)
    return rows


def drop_benchmark_overlap(train: list[Row]) -> tuple[list[Row], dict]:
    """Train rows whose state is an exact or near duplicate of any public benchmark item (typed-decisions,
    OpenDecisions, JevBench, DecisionPivot, BEV test), dropped; returns the kept rows and the drops per source."""
    from ..eval.systemone import benchmark_texts

    idx = NearDupIndex()
    sizes = {}
    for bench, texts in benchmark_texts().items():
        sizes[bench] = len(texts)
        for t in texts:
            idx.add(t)
    kept, dropped = [], Counter()
    for r in train:
        if idx.hits(r.state):
            dropped[r.source] += 1
        else:
            kept.append(r)
    print(json.dumps({"benchmark_states_indexed": sizes, "train_rows_dropped": dict(dropped)}), flush=True)
    return kept, {"indexed": sizes, "dropped_by_source": dict(dropped)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--synth", type=Path, default=None)
    ap.add_argument("--public-typed", type=Path, default=None, help="local tasksource shards (data/raw/tasksource)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-decontaminate", action="store_true", help="skip the public benchmark overlap check")
    ap.add_argument("--test-share", type=float, default=0.08, help="share of groups without a public test split held out")
    a = ap.parse_args()

    rows = collect(a.seed, a.synth, a.public_typed)
    splits = assign(rows, test_share=a.test_share, calib_share_of_eval=0.22)
    splits["test"] = sample_eval(splits["test"], TEST_CAP, a.seed)
    splits["calib"] = sample_eval(splits["calib"], CALIB_CAP, a.seed)
    train, dropped = drop_train_overlap(splits)
    contaminated: dict = {}
    if not a.no_decontaminate:
        train, contaminated = drop_benchmark_overlap(train)
    splits["train"] = balance(train, TRAIN_CAP, a.seed)

    a.out.mkdir(parents=True, exist_ok=True)
    for name, rs in splits.items():
        write_rows(rs, a.out / f"{name}.jsonl")
    stats = {
        "dropped_train_near_dups": dropped,
        "dropped_train_benchmark_overlap": contaminated,
        **{f"{name}_by_subtask": dict(Counter(f"{r.family}/{r.subtask}" for r in rs)) for name, rs in splits.items()},
        **{f"{name}_by_source": dict(Counter(r.source for r in rs)) for name, rs in splits.items()},
        "test_pairs": len({r.pair_id for r in splits["test"] if r.pair_id}),
    }
    (a.out / "stats.json").write_text(json.dumps(stats, indent=1))
    lock = write_lock(a.out, splits, {"seed": a.seed, "dropped_train_near_dups": dropped,
                                      "dropped_train_benchmark_overlap": contaminated})
    print(json.dumps({k: v for k, v in lock["files"].items()}, indent=1), "\nnear-dup train rows dropped by source:",
          json.dumps(dropped, indent=1))


if __name__ == "__main__":
    main()
