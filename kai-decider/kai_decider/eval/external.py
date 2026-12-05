"""Public decision benchmarks other deciders report on, scored through the print's own decision scorer.

    python -m kai_decider.eval.external --print prints/kai-decider-30b-glimmer.yaml --model <id or path> --seed 0 --out out.json

Typed Decisions (LocalLLaMA/typed-decisions, `all`, test: 400 cases, 2,000 typed questions, Apache-2.0): each
question becomes one lettered decision over its options (a `score` scale keeps its order), and the metrics are the
leaderboard's own (bench/score_with_jobs.py): accuracy of the argmax against the gold argmax, KL from the gold
distribution, Brier and 10-bin ECE. No Typed Decisions row is in the training data, so a print scores zero-shot.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..prints import load_print
from ..schema import Row, permutation, question_type
from .metrics import softmax
from .run import read_temperature

TD_REPO, TD_REVISION = "LocalLLaMA/typed-decisions", "e65960574d6012a7d4bdb87bf624ad4c9f9ae5f1"


def typed_decisions_rows(limit: int | None = None) -> list[Row]:
    from datasets import load_dataset

    ds = load_dataset(TD_REPO, "all", split="test", revision=TD_REVISION)
    rows = []
    for case in list(ds)[:limit]:
        state = json.dumps(json.loads(case["state"]), indent=1, ensure_ascii=False)
        qs, gold = json.loads(case["questions"]), json.loads(case["gold"])
        for qid, g in gold.items():
            q = qs[qid]
            keys = list(g["probabilities"])
            # a bare `noul` states a claim with no option texts
            crit = q.get("criteria") or {"true": "The statement is true.", "false": "The statement is false."}
            opts = [crit[int(k)] if isinstance(crit, list) else f"{k}: {crit[k]}" for k in keys]
            dist = [float(g["probabilities"][k]) for k in keys]
            rows.append(Row(id=f"{case['id']}/{qid}", family=f"td_{g['type']}", subtask=case["workflow"], state=state,
                            question=q["instructions"], options=opts, answer=int(np.argmax(dist)), group=case["id"],
                            source=TD_REPO, license="apache-2.0", label_method="gold", ordinal=g["type"] == "score",
                            label_dist=dist))
    return rows


def leaderboard_metrics(items: list[dict]) -> dict:
    """bench/score_with_jobs.py's formulas over (probs, gold dist) in the gold's option order."""
    acc, kls, briers, confs = [], [], [], []
    for it in items:
        p, g = it["probs"], it["gold"]
        acc.append(int(np.argmax(p)) == int(np.argmax(g)))
        kls.append(sum(gi * math.log(gi / max(pi, 1e-9)) for gi, pi in zip(g, p) if gi > 0))
        briers.append(sum((pi - gi) ** 2 for pi, gi in zip(p, g)))
        confs.append(max(p))
    n = len(acc)
    bins = defaultdict(lambda: [0, 0, 0.0])
    for ok, c in zip(acc, confs):
        b = bins[min(int(c * 10), 9)]
        b[0] += 1; b[1] += int(ok); b[2] += c
    ece = sum(t / n * abs(h / t - s / t) for t, h, s in bins.values())
    return {"n": n, "accuracy": sum(acc) / n, "kl_from_gold": sum(kls) / n, "brier": sum(briers) / n, "ece": ece}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", dest="print_path", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--limit", type=int, default=None, help="cases, for a quick check")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from .scorers import HFCausalScorer

    pc = load_print(a.print_path)
    rows = typed_decisions_rows(a.limit)
    scorer = HFCausalScorer(a.model, pc)
    t = read_temperature(a.model, a.temperature)
    t0 = time.time()
    scores = scorer.score(rows, a.seed)
    items = []
    for r, s in zip(rows, scores):
        perm = permutation(r, a.seed)
        shown = softmax(np.asarray(s), t[question_type(r)])
        canon = np.zeros(len(r.options))
        canon[perm] = shown  # shown position k holds canonical option perm[k]
        items.append({"id": r.id, "type": r.family[3:], "workflow": r.subtask, "probs": canon.tolist(), "gold": r.label_dist})
    res = {"benchmark": f"{TD_REPO}@{TD_REVISION}", "model": a.model, "seed": a.seed, "temperature": t,
           "overall": leaderboard_metrics(items),
           "by_type": {k: leaderboard_metrics([i for i in items if i["type"] == k]) for k in sorted({i["type"] for i in items})},
           "by_workflow": {k: leaderboard_metrics([i for i in items if i["workflow"] == k])
                           for k in sorted({i["workflow"] for i in items})},
           "seconds": time.time() - t0}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({**res, "items": items}, indent=1))
    print(json.dumps({"model": a.model, "seed": a.seed, **{k: round(v, 4) for k, v in res["overall"].items()}}))


if __name__ == "__main__":
    main()
