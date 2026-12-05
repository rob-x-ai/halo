"""Public System One benchmarks (typed decisions over a state), scored through a print's decision scorer or through a
published decider's own runtime, with each benchmark's own metric.

    python -m kai_decider.eval.systemone --bench opendecisions --print prints/kai-decider-30b-glimmer.yaml \
        --model <hub id or path> [--scorer hf|pipeline|http|strands|pplx] [--url ...] --seed 0 --out out.json

Benchmarks, each pinned to a revision. All are evaluation only: no item of any of them is in the training data.
- typed-decisions  LocalLLaMA/typed-decisions, test: 400 cases, 2,000 questions, soft gold; the leaderboard's metrics
                   (accuracy of the argmax, KL from gold, Brier, ECE).
- opendecisions    jgeuter/OpenDecisions: 2,352 items; Capability = (Intelligence + Calibration) / 2, by its own
                   scorer (vendored unchanged, MIT).
- jevbench         Benchmark Heaven's JevBench public tiers (original 72, easy 48, hard 111: 231 items); the share
                   answered right, as decider cards report it.
- decisionpivot    startlux-models/DecisionPivot v1.1: the 13 core families in full (accuracy and pair accuracy over
                   contrast groups) and up to 200 items of each reference task.
- bev              avbiswas/bev-decision, default test: a fixed random sample of questions; accuracy.

A question becomes one Row. Choice options and claims render as "key: description" and score levels as their own
text, in order and never shuffled: the rendering of the typed training rows. A print's scorer reads the option
letters; the standard runtimes (--scorer pipeline: transformers' decision pipeline, --scorer http: any /v1/systemone
server such as Ollama) and the published deciders (--scorer strands|pplx) get the question in its native typed form.
"""

from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..prints import load_print
from ..render import content_text, state_text, typed_options
from ..schema import MAX_OPTIONS, Row, permutation, question_type
from .external import leaderboard_metrics
from .metrics import softmax
from .run import read_temperature

PINS = {
    "typed-decisions": ("LocalLLaMA/typed-decisions", "e65960574d6012a7d4bdb87bf624ad4c9f9ae5f1"),
    "opendecisions": ("jgeuter/OpenDecisions", "ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe"),
    "jevbench": ("github:fstandhartinger/jevbench", "609a664e81f46e03731600bd7bd9f1b7a61257c5"),
    "decisionpivot": ("startlux-models/DecisionPivot", "3e3854f18f7aa27c9f9140a2ce35bd1dd470e02a"),
    "bev": ("avbiswas/bev-decision", "11ed9b5b879e7f9524e7c89c1037d498c54206f0"),
}
CACHE = Path.home() / ".cache" / "kai-decider-bench"
DP_REFERENCE_CAP = 200
BEV_N = 4000


def _truth(v) -> str | None:
    """A claim's answer as "true"/"false" from any of the spellings the benchmarks use."""
    if v is None:
        return None
    return {"yes": "true", "no": "false", "true": "true", "false": "false", "1": "true", "0": "false"}.get(str(v).strip().lower())


def so_row(iid: str, bench: str, sub: str, state, q: dict, gold, *, order: list[str] | None = None,
           group: str | None = None, dist: dict | None = None, extra: dict | None = None) -> Row:
    """One typed question as a Row, rendered as the decision runtimes render it. meta["so"] keeps the question in the
    System One form a runtime is sent (claim criteria under "true"/"false", choice options in `order`), the raw state
    when it is not text, and the answer keys."""
    qtype, crit = q["type"], q.get("criteria")
    if qtype == "noul":
        m = {_truth(k): v for k, v in crit.items()} if isinstance(crit, dict) else {}
        crit = {k: m[k] for k in ("true", "false") if m.get(k)} or None
        g = _truth(gold)
        d = None if dist is None else [float(dist.get(k, dist.get({"true": "yes", "false": "no"}[k], 0.0)))
                                       for k in ("true", "false")]
    elif qtype == "score":
        crit = crit if isinstance(crit, list) else list((crit or {}).values())
        g = None if gold is None else str(int(gold))
        d = None if dist is None else [float(dist.get(str(i), 0.0)) for i in range(len(crit))]
    else:
        if isinstance(crit, dict):
            crit = {k: crit[k] for k in (order or list(crit)) if k in crit}
        else:
            crit = {str(k): None for k in (order or crit)}
        g = None if gold is None else str(gold)
        d = None if dist is None else [float(dist.get(k, 0.0)) for k in crit]
    nq = {"type": qtype, "instructions": q.get("instructions") or iid, **({"criteria": crit} if crit else {})}
    keys, opts = typed_options(nq)
    if d is not None and sum(d) > 0:
        d = [x / sum(d) for x in d]
    ans = keys.index(g) if g in keys else (int(np.argmax(d)) if d else 0)
    return Row(id=iid, family=f"so_{qtype}", subtask=sub, state=state_text(state), question=content_text(nq["instructions"]),
               options=opts, answer=ans, group=group or iid, source=bench, license="", label_method="gold",
               ordinal=qtype == "score", label_dist=d,
               meta={"so": {"question": nq, "keys": keys, "state": None if isinstance(state, str) else state},
                     "gold_key": keys[ans], **(extra or {})})


# ----------------------------------------------------------------------------------------------- loaders

def _hf_file(bench: str, path: str) -> Path:
    from huggingface_hub import hf_hub_download

    repo, rev = PINS[bench]
    return Path(hf_hub_download(repo, path, repo_type="dataset", revision=rev))


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").split("\n") if line.strip()]


def load_typed_decisions(limit: int | None) -> list[Row]:
    from datasets import load_dataset

    repo, rev = PINS["typed-decisions"]
    rows = []
    for case in list(load_dataset(repo, "all", split="test", revision=rev))[:limit]:
        qs, gold = json.loads(case["questions"]), json.loads(case["gold"])
        for qid, g in gold.items():
            dist = {str(k): float(v) for k, v in g["probabilities"].items()}
            top = max(dist, key=dist.get)
            rows.append(so_row(f"{case['id']}/{qid}", "typed-decisions", case["workflow"], json.loads(case["state"]),
                               qs[qid], top, order=list(dist), group=case["id"], dist=dist))
    return rows


def load_opendecisions(limit: int | None) -> list[Row]:
    items = _jsonl(_hf_file("opendecisions", "opendecisions.jsonl"))[:limit]
    return [so_row(it["id"], "opendecisions", it["family"], it["state"], it["question"], it["expected"],
                   order=it["labels"], group=it.get("group"), extra={"tier": it["tier"], "language": it.get("language")})
            for it in items]


def load_jevbench(limit: int | None) -> list[Row]:
    _, rev = PINS["jevbench"]
    rows = []
    for split in ("original", "easy", "hard"):
        p = CACHE / f"jevbench-{rev[:12]}-{split}.jsonl"
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://raw.githubusercontent.com/fstandhartinger/jevbench/{rev}/datasets/public/{split}.jsonl"
            p.write_bytes(urllib.request.urlopen(url, timeout=60).read())
        for it in _jsonl(p):
            rows.append(so_row(it["id"], "jevbench", split, it["state"], it["question"], it["expected"],
                               order=it["labels"], group=it.get("group"), extra={"tier": split, "family_src": it["family"]}))
    return rows[:limit]


def load_decisionpivot(limit: int | None, cap: int | None = DP_REFERENCE_CAP) -> list[Row]:
    from huggingface_hub import snapshot_download

    repo, rev = PINS["decisionpivot"]
    root = Path(snapshot_download(repo, repo_type="dataset", revision=rev,
                                  allow_patterns=["tasks/*/items.jsonl", "tasks/*/task.json"]))
    rows = []
    for tdir in sorted((root / "tasks").iterdir()):
        card = json.loads((tdir / "task.json").read_text())
        items = _jsonl(tdir / "items.jsonl")
        if cap and card.get("track") != "core" and len(items) > cap:
            groups = defaultdict(list)
            for it in items:
                groups[it.get("group") or it["id"]].append(it)
            keys = sorted(groups)
            random.Random(0).shuffle(keys)
            items = []
            for k in keys:
                if len(items) >= cap:
                    break
                items.extend(groups[k])
        for it in items:
            q = it["questions"]["q"]
            soft = it.get("soft")
            rows.append(so_row(it["id"], "decisionpivot", card["task"], it["state"], q, it.get("gold"),
                               group=it.get("group"), dist=soft,
                               extra={"track": card.get("track"), "group_kind": card.get("group_kind"),
                                      "level": (it.get("meta") or {}).get("level")}))
    return rows[:limit]


def load_bev(limit: int | None) -> list[Row]:
    import pandas as pd

    df = pd.read_parquet(_hf_file("bev", "data/test.parquet"))
    qs = []
    for i, r in enumerate(df.itertuples(index=False)):
        for qid, q in json.loads(r.questions_json).items():
            qs.append((i, qid, r.state, q, r.domain))
    random.Random(0).shuffle(qs)
    rows = []
    for i, qid, state, q, domain in qs[: limit or BEV_N]:
        q = dict(q)
        label = q.pop("label", None)
        if q.get("type") not in ("choice", "noul", "score") or label is None:
            continue
        rows.append(so_row(f"bev-{i}/{qid}", "bev", domain, state, q, label, group=f"bev-{i}"))
    return rows


def benchmark_texts() -> dict[str, list[str]]:
    """Every state of every benchmark here (DecisionPivot uncapped, all of BEV's test), for decontaminating training data."""
    import pandas as pd

    out = {b: sorted({r.state for r in LOADERS[b](None)}) for b in ("typed-decisions", "opendecisions", "jevbench")}
    out["decisionpivot"] = sorted({r.state for r in load_decisionpivot(None, cap=None)})
    out["bev"] = sorted(set(pd.read_parquet(_hf_file("bev", "data/test.parquet"))["state"].astype(str)))
    return out


LOADERS = {"typed-decisions": load_typed_decisions, "opendecisions": load_opendecisions, "jevbench": load_jevbench,
           "decisionpivot": load_decisionpivot, "bev": load_bev}


# ----------------------------------------------------------------------------------------------- metrics

def _onehot_items(rows: list[Row], probs: list[list[float]]) -> list[dict]:
    return [{"probs": p, "gold": r.label_dist or list(np.eye(len(r.options))[r.answer])} for r, p in zip(rows, probs)]


def _by(rows, probs, key) -> dict:
    groups = defaultdict(list)
    for r, p in zip(rows, probs):
        groups[key(r)].append((r, p))
    return {k: leaderboard_metrics(_onehot_items([r for r, _ in v], [p for _, p in v])) for k, v in sorted(groups.items())}


def _pair_accuracy(rows, probs) -> tuple[float | None, int]:
    groups = defaultdict(list)
    for r, p in zip(rows, probs):
        if r.meta.get("group_kind") == "contrast" and r.group:
            groups[r.group].append(int(np.argmax(p)) == r.answer)
    full = [all(v) for v in groups.values() if len(v) >= 2]
    return (float(np.mean(full)) if full else None), len(full)


def metric(bench: str, rows: list[Row], probs: list[list[float]]) -> dict:
    out = {"overall": leaderboard_metrics(_onehot_items(rows, probs)),
           "by_type": _by(rows, probs, lambda r: r.family[3:])}
    if bench == "opendecisions":
        from .vendor.opendecisions_score import score as od_score

        tasks = _jsonl(_hf_file("opendecisions", "opendecisions.jsonl"))
        by_id = {r.id: (r, p) for r, p in zip(rows, probs)}
        preds = []
        for t in tasks:
            if t["id"] not in by_id:
                continue
            r, p = by_id[t["id"]]
            keys = r.meta["so"]["keys"]
            d = dict(zip(keys, p))
            if r.family == "so_noul":
                d = {"yes": d["true"], "no": d["false"]}
            preds.append({"id": t["id"], "probs": d})
        out["official"] = od_score(tasks, preds)
        out["headline"] = {"capability": out["official"]["capability"]}
    elif bench == "jevbench":
        out["by_tier"] = _by(rows, probs, lambda r: r.meta["tier"])
        out["headline"] = {"accuracy": out["overall"]["accuracy"] * 100}
    elif bench == "decisionpivot":
        core = [(r, p) for r, p in zip(rows, probs) if r.meta.get("track") == "core"]
        ref = [(r, p) for r, p in zip(rows, probs) if r.meta.get("track") != "core"]
        per_task = {}
        for task, v in sorted(_by(rows, probs, lambda r: r.subtask).items()):
            sel = [(r, p) for r, p in zip(rows, probs) if r.subtask == task]
            pa, n = _pair_accuracy([r for r, _ in sel], [p for _, p in sel])
            per_task[task] = {**v, "pair_accuracy": pa, "n_pairs": n}
        core_tasks = sorted({r.subtask for r, _ in core})
        pas = [per_task[t]["pair_accuracy"] for t in core_tasks if per_task[t]["pair_accuracy"] is not None]
        out["per_task"] = per_task
        out["headline"] = {
            "core_accuracy": float(np.mean([per_task[t]["accuracy"] for t in core_tasks])) * 100 if core_tasks else None,
            "core_pair_accuracy": float(np.mean(pas)) * 100 if pas else None,
            "reference_accuracy": float(np.mean([per_task[t]["accuracy"] for t in sorted({r.subtask for r, _ in ref})])) * 100
            if ref else None}
    elif bench == "bev":
        out["by_domain"] = _by(rows, probs, lambda r: r.subtask)
        out["headline"] = {"accuracy": out["overall"]["accuracy"] * 100}
    else:  # typed-decisions: soft gold
        out["by_workflow"] = _by(rows, probs, lambda r: r.subtask)
        out["headline"] = {"accuracy": out["overall"]["accuracy"], "kl": out["overall"]["kl_from_gold"]}
    return out


# ----------------------------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=list(LOADERS), required=True)
    ap.add_argument("--print", dest="print_path", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--scorer", choices=["hf", "pipeline", "http", "strands", "pplx"], default="hf",
                    help="hf: our letter readout; pipeline: transformers' decision pipeline on --model; http: a "
                         "/v1/systemone server at --url serving --model (Ollama, llama-server, transformers serve)")
    ap.add_argument("--url", default="http://127.0.0.1:11434/v1/systemone")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--limit", type=int, default=None, help="items, for a quick check (bev: the sample size)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from . import scorers

    pc = load_print(a.print_path)
    rows = LOADERS[a.bench](a.limit)
    too_many = [r.id for r in rows if len(r.options) > MAX_OPTIONS]  # past what a System One choice takes, for every model
    rows = [r for r in rows if len(r.options) <= MAX_OPTIONS]
    if a.scorer == "hf":
        scorer = scorers.HFCausalScorer(a.model, pc)
        t = read_temperature(a.model, a.temperature)
    else:
        scorer = {"pipeline": lambda: scorers.PipelineScorer(a.model), "http": lambda: scorers.SystemOneHTTPScorer(a.url, a.model),
                  "strands": lambda: scorers.StrandsScorer(a.model), "pplx": lambda: scorers.PplxScorer(a.model)}[a.scorer]()
        t = None
    t0 = time.time()
    raw = scorer.score(rows, a.seed)
    probs = []
    for r, s in zip(rows, raw):
        perm = permutation(r, a.seed)
        shown = np.asarray(s, dtype=float) if t is None else softmax(np.asarray(s), t[question_type(r)])
        canon = np.zeros(len(r.options))
        canon[perm] = shown  # shown position k holds canonical option perm[k]
        probs.append((canon / canon.sum()).tolist())
    res = {"benchmark": f"{PINS[a.bench][0]}@{PINS[a.bench][1]}", "bench": a.bench, "model": a.model,
           "scorer": a.scorer, "seed": a.seed, "temperature": t, "n": len(rows),
           "over_window": len(getattr(scorer, "over_window", []) or []), f"excluded_over_{MAX_OPTIONS}_options": len(too_many),
           **metric(a.bench, rows, probs),
           "seconds": time.time() - t0}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    items = [{"id": r.id, "type": r.family[3:], "sub": r.subtask, "keys": r.meta["so"]["keys"], "probs": p,
              "gold": r.meta["gold_key"]} for r, p in zip(rows, probs)]
    a.out.write_text(json.dumps({**res, "items": items}, indent=1))
    print(json.dumps({"bench": a.bench, "model": a.model, "seed": a.seed, **res["headline"],
                      "accuracy": round(res["overall"]["accuracy"], 4)}))


if __name__ == "__main__":
    main()
