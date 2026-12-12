"""Held-out results beyond the eval command's own table, computed from the files it writes (--out) with no model run:
accuracy on the test rows whose slice the build keeps out of training, and a bootstrap interval for the
decision-score gain of a fine-tune over its base model.

    python -m kai_decider.eval.slices --base base-s0.json base-s1.json base-s2.json \
        --ft ft-s0.json ft-s1.json ft-s2.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..schema import CORE_FAMILIES
from .run import DEFAULT_DATA, load_split

# meta flags the build sets on the test rows of a slice (a tool, domain, intent, policy rule or workflow) that no
# training row contains
ABSENT_FLAGS = ("unseen_tool", "unseen_domain", "unseen_intent", "unseen_rule", "unseen_workflow")
RESAMPLES = 10000


def row_scores(paths: list[Path]) -> dict[str, dict]:
    """{row id: {family, meta, right, counted}} over the runs in `paths`: `right` is the share of runs whose top option
    is the answer, `counted` the share that count in the decision score (an ordinal row counts within one level).
    Raises ValueError when the runs do not hold the same rows."""
    rows: dict[str, dict] = {}
    for n, path in enumerate(paths):
        items = json.loads(Path(path).read_text())["items"]
        if n and {i["id"] for i in items} != set(rows):
            raise ValueError(f"{path} holds other rows than {paths[0]}: compare runs of one split")
        for i in items:
            off = abs(int(np.argmax(i["probs"])) - i["answer"])
            r = rows.setdefault(i["id"], {"family": i["family"], "meta": i.get("meta") or {}, "right": 0.0, "counted": 0.0})
            r["right"] += (off == 0) / len(paths)
            r["counted"] += (off <= 1 if i["family"] == "policy_severity" else off == 0) / len(paths)
    return rows


def absent_slices(base: dict[str, dict], ft: dict[str, dict]) -> dict:
    """Accuracy (%) of base and fine-tune on the rows that carry an absent-slice flag: all of them, by family and by
    family and flag."""
    cells: dict[str, list[str]] = defaultdict(list)
    for rid, r in ft.items():
        flags = [f for f in ABSENT_FLAGS if r["meta"].get(f)]
        if flags:
            cells["all"].append(rid)
            cells[r["family"]].append(rid)
            for f in flags:
                cells[f"{r['family']}/{f}"].append(rid)
    return {name: {"rows": len(ids), "base": 100 * float(np.mean([base[i]["right"] for i in ids])),
                   "ft": 100 * float(np.mean([ft[i]["right"] for i in ids]))} for name, ids in sorted(cells.items())}


def gain_interval(base: dict[str, dict], ft: dict[str, dict], group: dict[str, str], resamples: int = RESAMPLES,
                  seed: int = 0) -> dict:
    """The decision score of base and fine-tune and the 95% interval of their difference, from a paired bootstrap
    that resamples the split groups of each core family and scores both models on the same resample."""
    rng = np.random.default_rng(seed)
    score = {"base": 0.0, "ft": 0.0}
    draws = {"base": np.zeros(resamples), "ft": np.zeros(resamples)}
    for fam in CORE_FAMILIES:
        by_group: dict[str, list[str]] = defaultdict(list)
        for rid in sorted(ft):
            if ft[rid]["family"] == fam:
                by_group[group[rid]].append(rid)
        if not by_group:
            raise ValueError(f"no {fam} rows: the decision score needs every core family")
        ids = list(by_group.values())
        rows = np.array([len(g) for g in ids], dtype=float)
        pick = rng.integers(0, len(ids), size=(resamples, len(ids)))
        for side, scores in (("base", base), ("ft", ft)):
            counted = np.array([sum(scores[i]["counted"] for i in g) for g in ids])
            score[side] += 100 * counted.sum() / rows.sum() / len(CORE_FAMILIES)
            draws[side] += 100 * counted[pick].sum(axis=1) / rows[pick].sum(axis=1) / len(CORE_FAMILIES)
    lo, hi = np.percentile(draws["ft"] - draws["base"], [2.5, 97.5])
    return {"base": score["base"], "ft": score["ft"], "gain": score["ft"] - score["base"],
            "gain_95": [float(lo), float(hi)], "resamples": resamples}


def main() -> None:
    ap = argparse.ArgumentParser(description="absent-slice accuracies and the bootstrap interval of the gain")
    ap.add_argument("--base", type=Path, nargs="+", required=True, help="eval outputs of the base model, one per seed")
    ap.add_argument("--ft", type=Path, nargs="+", required=True, help="eval outputs of the fine-tune, one per seed")
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    base, ft = row_scores(a.base), row_scores(a.ft)
    if set(base) != set(ft):
        raise SystemExit("the base and fine-tune runs hold different rows: compare runs of one split")
    group = {r.id: r.group for r in load_split(a.data, a.split)}
    print(json.dumps({"runs": {"base": len(a.base), "ft": len(a.ft)}, "decision_score": gain_interval(base, ft, group),
                      "absent_slices": absent_slices(base, ft)}, indent=1))


if __name__ == "__main__":
    main()
