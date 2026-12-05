"""Decision metrics over per-row option probabilities (canonical option order). numpy only."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from ..schema import CORE_FAMILIES

ECE_BINS = 15


def softmax(x: np.ndarray, t: float = 1.0) -> np.ndarray:
    z = np.asarray(x, dtype=np.float64) / t
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = ECE_BINS) -> float:
    """Top-label expected calibration error, equal-width bins."""
    if len(conf) == 0:
        return float("nan")
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def macro_f1(y: list[int], p: list[int], n_classes: int) -> float:
    f1s = []
    for c in range(n_classes):
        tp = sum(1 for a, b in zip(y, p) if a == c and b == c)
        fp = sum(1 for a, b in zip(y, p) if a != c and b == c)
        fn = sum(1 for a, b in zip(y, p) if a == c and b != c)
        if tp + fp + fn == 0:
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else float("nan")


def qwk(y: list[int], p: list[int], k: int) -> float:
    o = np.zeros((k, k))
    for a, b in zip(y, p):
        o[a, b] += 1
    w = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    e = np.outer(o.sum(1), o.sum(0)) / max(o.sum(), 1)
    den = (w * e).sum()
    return float(1 - (w * o).sum() / den) if den else float("nan")


def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
    """items: {id, family, subtask, pair_id, answer, probs, n_options, escalate_index|None, meta}"""
    out: dict[str, Any] = {"n": len(items)}
    by_fam: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_fam[it["family"]].append(it)
    fam_acc = {}
    for fam, its in sorted(by_fam.items()):
        probs = [np.asarray(i["probs"]) for i in its]
        pred = [int(p.argmax()) for p in probs]
        gold = [i["answer"] for i in its]
        correct = np.array([a == b for a, b in zip(pred, gold)], dtype=float)
        conf = np.array([p.max() for p in probs])
        brier = float(np.mean([((p - np.eye(len(p))[g]) ** 2).sum() for p, g in zip(probs, gold)]))
        nll = float(np.mean([-np.log(max(p[g], 1e-12)) for p, g in zip(probs, gold)]))
        res = {"n": len(its), "accuracy": float(correct.mean()), "ece": ece(conf, correct), "brier": brier, "nll": nll}
        if fam != "routing":
            res["macro_f1"] = macro_f1(gold, pred, max(len(p) for p in probs))
        pairs: dict[str, list[bool]] = defaultdict(list)
        for i, c in zip(its, correct):
            if i.get("pair_id"):
                pairs[i["pair_id"]].append(bool(c))
        full = [v for v in pairs.values() if len(v) >= 2]
        if full:
            res["pair_accuracy"] = float(np.mean([all(v) for v in full]))
            res["n_pairs"] = len(full)
        if fam == "policy_severity":
            k = len(probs[0])
            exp_level = [float((p * np.arange(k)).sum()) for p in probs]
            res["mae_argmax"] = float(np.mean([abs(a - b) for a, b in zip(pred, gold)]))
            res["mae_expected"] = float(np.mean([abs(a - b) for a, b in zip(exp_level, gold)]))
            res["within_one"] = float(np.mean([abs(a - b) <= 1 for a, b in zip(pred, gold)]))
            res["qwk"] = qwk(gold, pred, k)
        if fam == "routing":
            esc_gold = [i["answer"] == i["n_options"] - 1 for i in its]
            esc_pred = [p == i["n_options"] - 1 for p, i in zip(pred, its)]
            tp = sum(a and b for a, b in zip(esc_gold, esc_pred))
            res["escalate_precision"] = tp / max(sum(esc_pred), 1)
            res["escalate_recall"] = tp / max(sum(esc_gold), 1)
        subs: dict[str, list[float]] = defaultdict(list)
        for i, c in zip(its, correct):
            subs[i["subtask"]].append(c)
        res["by_subtask"] = {k: {"n": len(v), "accuracy": float(np.mean(v))} for k, v in sorted(subs.items())}
        for flag in ("unseen_tool", "unseen_intent", "unseen_workflow"):
            sel = [c for i, c in zip(its, correct) if (i.get("meta") or {}).get(flag)]
            if sel:
                res[f"accuracy_{flag}"] = float(np.mean(sel))
        out[fam] = res
        # An ordinal family counts by within-one accuracy: its 9 levels are deciles of a continuous score, and exact
        # match is near chance for every model (15-18% on v0, chance 11%). Exact accuracy is still reported.
        if fam in CORE_FAMILIES:  # typed rows are reported on their own, outside the headline
            fam_acc[fam] = res["within_one"] if "within_one" in res else res["accuracy"]
    all_conf = np.array([max(i["probs"]) for i in items])
    all_corr = np.array([int(np.argmax(i["probs"])) == i["answer"] for i in items], dtype=float)
    out["overall"] = {
        # headline: the unweighted mean of the family accuracies, so no family dominates by row count
        "decision_score": float(np.mean(list(fam_acc.values()))) * 100 if fam_acc else float("nan"),
        "decision_score_exact": float(np.mean([out[f]["accuracy"] for f in fam_acc])) * 100 if fam_acc else float("nan"),
        "micro_accuracy": float(all_corr.mean()) if len(items) else float("nan"),
        "ece": ece(all_conf, all_corr),
    }
    return out


def fit_temperature(logits: list[np.ndarray], gold: list[int]) -> float:
    """One temperature minimising NLL: a coarse log grid, then golden-section refinement."""
    def nll(t: float) -> float:
        return float(np.mean([-np.log(max(softmax(l, t)[g], 1e-12)) for l, g in zip(logits, gold)]))

    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 60))
    best = float(grid[int(np.argmin([nll(t) for t in grid]))])
    lo, hi = best / 1.3, best * 1.3
    g = (np.sqrt(5) - 1) / 2
    for _ in range(40):
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        if nll(a) < nll(b):
            hi = b
        else:
            lo = a
    return float((lo + hi) / 2)
