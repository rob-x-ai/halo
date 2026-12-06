"""The eval command: score one model on the locked held-out set at one shuffle seed.

    python -m kai_decider.eval.run --print prints/kai-decider-30b-glimmer.yaml --model <hub id or path> --seed 0

Needs no token and installs nothing: torch, transformers, datasets and numpy, as in the Halo image. The data is
read from a local directory (--data) or from the public dataset repo. Temperatures, one per System One question
type, come from --temperature (one for all), else from decision_config.json beside the model, else 1.0; accuracy does
not depend on them. --fit-temperature-on calib fits them and writes decision_config.json, which decision_files reads.

Baselines: --scorer strands|pplx runs a published decision runtime instead of a chat model (the comparison table,
not the judged number).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..prints import load_print
from ..schema import QUESTION_TYPES, Row, permutation, question_type
from .metrics import fit_temperature, softmax, summarize

DEFAULT_DATA = "kroonen-ai/kai-decider-data"


def load_split(data: str, split: str) -> list[Row]:
    """The rows of `<split>.jsonl` in a local folder, or of `data/<split>.jsonl` in a dataset repo, read line by line:
    `datasets` would infer one schema for every split, and a field that is null in the first rows breaks that."""
    p = Path(data)
    if not p.exists():
        from huggingface_hub import hf_hub_download

        p = Path(hf_hub_download(data, f"data/{split}.jsonl", repo_type="dataset")).parent
    with (p / f"{split}.jsonl").open() as f:
        return [Row.from_json(json.loads(l)) for l in f if l.strip()]


MIN_FIT_ROWS = 30  # fewer calibration rows of a question type than this: it takes the temperature fitted on all


def _per_type(t: float | dict) -> dict[str, float]:
    return {k: float(t[k]) for k in QUESTION_TYPES} if isinstance(t, dict) else dict.fromkeys(QUESTION_TYPES, float(t))


def read_temperature(model: str, explicit: float | None) -> dict[str, float]:
    """Temperatures per question type: `explicit` for all, else decision_config.json beside the model, else 1.0."""
    if explicit is not None:
        return _per_type(explicit)
    p = Path(model) / "decision_config.json"
    if p.exists():
        return _per_type(json.loads(p.read_text()).get("temperature", 1.0))
    try:
        from huggingface_hub import hf_hub_download

        return _per_type(json.loads(Path(hf_hub_download(model, "decision_config.json")).read_text())["temperature"])
    except Exception:
        return _per_type(1.0)


def fit_temperatures(items: list[dict]) -> tuple[dict[str, float], dict[str, int]]:
    """One temperature per question type minimising NLL on `items` (to_items at T=1), and the rows each was fit on."""
    every = fit_temperature([np.array(i["logits"]) for i in items], [i["answer"] for i in items])
    temps, counts = {}, {}
    for t in QUESTION_TYPES:
        sel = [i for i in items if i["question_type"] == t]
        counts[t] = len(sel)
        temps[t] = fit_temperature([np.array(i["logits"]) for i in sel], [i["answer"] for i in sel]) \
            if len(sel) >= MIN_FIT_ROWS else every
    return temps, counts


def to_items(rows: list[Row], scores: list[np.ndarray], seed: int, kind: str, temps: dict[str, float]) -> list[dict]:
    items = []
    for r, s in zip(rows, scores):
        perm = permutation(r, seed)
        canon = np.zeros(len(r.options))
        canon[perm] = s  # position k shows option perm[k]
        probs = softmax(canon, temps[question_type(r)]) if kind == "logits" else canon / canon.sum()
        items.append({"id": r.id, "family": r.family, "subtask": r.subtask, "pair_id": r.pair_id, "answer": r.answer,
                      "question_type": question_type(r),
                      "n_options": len(r.options), "probs": probs.tolist(),
                      "logits": canon.tolist() if kind == "logits" else None, "meta": r.meta})
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", dest="print_path", required=True)
    ap.add_argument("--model", default=None, help="defaults to the print's base model")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--scorer", choices=["hf", "strands", "pplx"], default="hf")
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--fit-temperature-on", default=None, help="split to fit T on (e.g. calib); writes it to --out")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--latency", type=int, default=0, help="rows to time at batch 1")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    pc = load_print(a.print_path)
    model = a.model or pc.hub_id
    revision = a.revision or (pc.revision if model == pc.hub_id else None)
    if a.scorer == "hf":
        from .scorers import HFCausalScorer
        scorer = HFCausalScorer(model, pc, revision=revision)
    elif a.scorer == "strands":
        from .scorers import StrandsScorer
        scorer = StrandsScorer(model)
    else:
        from .scorers import PplxScorer
        scorer = PplxScorer(model)

    result: dict = {"model": model, "revision": revision, "print": pc.name, "scorer": a.scorer, "seed": a.seed,
                    "data": a.data, "split": a.split}
    t = read_temperature(model, a.temperature) if scorer.returns == "logits" else _per_type(1.0)
    if a.fit_temperature_on and scorer.returns == "logits":
        cal = load_split(a.data, a.fit_temperature_on)[: a.limit]
        cs = scorer.score(cal, a.seed)
        t, counts = fit_temperatures(to_items(cal, cs, a.seed, "logits", _per_type(1.0)))
        result["fitted_on"], result["fit_rows"] = a.fit_temperature_on, counts
        if Path(model).is_dir():  # a local print: the fitted temperatures ship beside its weights
            (Path(model) / "decision_config.json").write_text(json.dumps(
                {"temperature": t, "fit_rows": counts, "fitted_on": a.fit_temperature_on, "data": str(a.data),
                 "seed": a.seed, "print": pc.name, "answer_prefill": pc.answer_prefill,
                 "template_kwargs": pc.eval_template_kwargs}, indent=1))
    result["temperature"] = t

    rows = load_split(a.data, a.split)[: a.limit]
    scores = scorer.score(rows, a.seed)
    items = to_items(rows, scores, a.seed, scorer.returns, t)
    result["metrics"] = summarize(items)
    result["over_window"] = sorted(set(getattr(scorer, "over_window", [])))  # scored as uniform guesses
    if scorer.returns == "logits" and t != _per_type(1.0):
        result["metrics_t1"] = summarize(to_items(rows, scores, a.seed, "logits", _per_type(1.0)))["overall"]
    if a.latency:
        lat = scorer.latency_ms(rows[: a.latency])
        result["latency_ms"] = {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
                                "n": len(lat)}
    o = result["metrics"]["overall"]
    print(json.dumps({"model": model, "seed": a.seed, "decision_score": round(o["decision_score"], 2),
                      "ece": round(o["ece"], 4), "temperature": {k: round(v, 4) for k, v in t.items()},
                      **{f: round(result["metrics"][f]["accuracy"] * 100, 2) for f in result["metrics"]
                         if isinstance(result["metrics"][f], dict) and "accuracy" in result["metrics"][f]}}))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({**result, "items": items}, indent=1, default=float))


if __name__ == "__main__":
    main()
