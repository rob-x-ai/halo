"""The public-benchmark table: every model's System One results (so-<bench>-<label>-s<seed>.json), as Markdown.

    python -m kai_decider.eval.compare --results ../../results [--models glimmer-base,strands-v2-31b,v1-soup]

One cell per model and benchmark, the mean over the seeds present (with the seed count when more than one), on each
benchmark's headline metric: Typed Decisions accuracy (KL from gold beside it), OpenDecisions Capability, JevBench
public accuracy, DecisionPivot core pair accuracy and reference accuracy, BEV sample accuracy.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

COLUMNS = [  # (bench, headline key, column title, scale)
    ("typed-decisions", "accuracy", "Typed Decisions acc", 1.0),
    ("typed-decisions", "kl", "TD KL (lower better)", 1.0),
    ("opendecisions", "capability", "OpenDecisions Capability", 1.0),
    ("jevbench", "accuracy", "JevBench public", 1.0),
    ("decisionpivot", "core_pair_accuracy", "DecisionPivot core pair", 1.0),
    ("decisionpivot", "reference_accuracy", "DecisionPivot reference", 1.0),
    ("bev", "accuracy", "BEV (sample)", 1.0),
]
NAME = re.compile(r"^so-(?P<bench>typed-decisions|opendecisions|jevbench|decisionpivot|bev)-(?P<label>.+)-s(?P<seed>\d+)\.json$")


def collect(results: Path) -> dict:
    cells: dict = defaultdict(lambda: defaultdict(list))
    for p in sorted(results.glob("so-*.json")):
        m = NAME.match(p.name)
        if not m:
            continue  # quick-check files (-l<N>) and others
        d = json.loads(p.read_text())
        for bench, key, _, _ in COLUMNS:
            if bench == m["bench"] and d["headline"].get(key) is not None:
                cells[m["label"]][(bench, key)].append(float(d["headline"][key]))
    return cells


def table(cells: dict, models: list[str] | None = None) -> str:
    models = models or sorted(cells)
    head = "| Model | " + " | ".join(c[2] for c in COLUMNS) + " |"
    lines = [head, "|---|" + "---:|" * len(COLUMNS)]
    for m in models:
        row = []
        for bench, key, _, scale in COLUMNS:
            v = cells.get(m, {}).get((bench, key), [])
            if not v:
                row.append("–")
                continue
            fmt = "{:.4f}" if bench == "typed-decisions" else "{:.1f}"
            row.append(fmt.format(np.mean(v) * scale) + (f" ({len(v)} seeds)" if len(v) > 1 else ""))
        lines.append(f"| {m} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--models", default=None)
    a = ap.parse_args()
    print(table(collect(a.results), a.models.split(",") if a.models else None))


if __name__ == "__main__":
    main()
