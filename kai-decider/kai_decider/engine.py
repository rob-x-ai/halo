"""The System One interface of a KAI Decider print: a state and named typed questions in, typed answers out.

    from kai_decider.engine import DecisionEngine
    engine = DecisionEngine("/path/or/hub-id/of/a/print")
    engine.evaluate({"state": "...", "questions": {"urgent": {"type": "noul", "instructions": "This needs a reply today."}}})

A decision model reads a state and typed questions and returns a probability for every option, without writing
text. Requests and answers follow the System One schema (TypeSafe AI). Each question is evaluated on its own, as one
row (the state, the question, the lettered options; the rendering the print was trained and scored on), and all
questions of a request go through the model in one batch: one forward pass per question, no generation. A question's
probabilities are the print's letter logits at the answer position, scaled by its fitted temperature
(decision_config.json).

Answers:
  noul    {"type": "noul", "noul": P(true)}
  choice  {"type": "choice", "choice": the most probable option, "confidence": (p_max - 1/n) / (1 - 1/n),
           "probabilities": {option: p}}
  score   {"type": "score", "score": expected level, "confidence": max(0, 1 - sum_i p_i |i - m| / MAD_uniform)
           (m the most probable level, MAD_uniform = mean_i |i - (n - 1) / 2|), "legend": {"0": level text, ...},
           "probabilities": {"0": p, ...}}
There is no "unknown" answer: a low probability or confidence is the signal to hand the case on.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .eval.metrics import softmax
from .eval.run import read_temperature
from .eval.systemone import BARE_NOUL, so_row
from .prints import load_print
from .schema import LETTERS, Row, permutation

DEFAULT_PRINT = Path(__file__).resolve().parent.parent / "prints" / "kai-decider-30b-glimmer.yaml"
TYPES = ("noul", "choice", "score")


class RequestError(ValueError):
    """A request the engine cannot answer; the message says why."""


def _text(x) -> str:
    return x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)


def normalize_question(qid: str, q) -> dict:
    """One question of a request, checked and with every text field as a string."""
    if not isinstance(q, dict) or q.get("type") not in TYPES:
        raise RequestError(f"question {qid!r}: type must be one of {', '.join(TYPES)}")
    if q.get("instructions") in (None, ""):
        raise RequestError(f"question {qid!r}: instructions are required")
    out = {"type": q["type"], "instructions": _text(q["instructions"])}
    crit = q.get("criteria")
    if q["type"] == "noul":
        if crit is not None:
            if not isinstance(crit, dict) or not set(crit) <= {"true", "false"}:
                raise RequestError(f"question {qid!r}: noul criteria are {{\"true\": ..., \"false\": ...}}")
            out["criteria"] = {k: _text(crit[k]) if crit.get(k) is not None else BARE_NOUL[k] for k in ("true", "false")}
    elif q["type"] == "choice":
        if not isinstance(crit, dict) or not 2 <= len(crit) <= len(LETTERS):
            raise RequestError(f"question {qid!r}: choice criteria map 2 to {len(LETTERS)} option names to descriptions")
        out["criteria"] = {str(k): (None if v is None else _text(v)) for k, v in crit.items()}
    else:
        if not isinstance(crit, list) or not 2 <= len(crit) <= len(LETTERS):
            raise RequestError(f"question {qid!r}: score criteria are a list of 2 to {len(LETTERS)} levels, lowest first")
        out["criteria"] = [_text(x) for x in crit]
    return out


def typed_answer(row: Row, p: np.ndarray) -> dict:
    """The System One answer for one question from its probabilities in canonical option order."""
    keys, qtype = row.meta["so"]["keys"], row.meta["so"]["question"]["type"]
    p = np.asarray(p, dtype=float)
    n = len(keys)
    if qtype == "noul":
        return {"type": "noul", "noul": float(p[keys.index("true")])}
    if qtype == "choice":
        i = int(np.argmax(p))
        return {"type": "choice", "choice": keys[i], "confidence": max(0.0, float((p[i] - 1 / n) / (1 - 1 / n))),
                "probabilities": {k: float(x) for k, x in zip(keys, p)}}
    levels = np.arange(n)
    m = int(np.argmax(p))
    mad_uniform = float(np.mean(np.abs(levels - (n - 1) / 2)))
    conf = max(0.0, 1.0 - float((p * np.abs(levels - m)).sum()) / mad_uniform) if mad_uniform > 0 else 1.0
    return {"type": "score", "score": float((p * levels).sum()), "confidence": conf,
            "legend": {k: row.options[i] for i, k in enumerate(keys)},
            "probabilities": {k: float(x) for k, x in zip(keys, p)}}


class DecisionEngine:
    def __init__(self, model: str, print_path: str | Path | None = None, temperature: float | None = None,
                 device: str = "cuda"):
        from .eval.scorers import HFCausalScorer

        self.pc = load_print(str(print_path or DEFAULT_PRINT))
        self.scorer = HFCausalScorer(model, self.pc, device=device)
        self.temperature = read_temperature(model, temperature)
        self.name = self.pc.name

    def rows(self, request: dict) -> list[tuple[str, Row]]:
        if not isinstance(request, dict) or request.get("state") is None:
            raise RequestError("a request has a state and questions")
        qs = request.get("questions")
        if not isinstance(qs, dict) or not qs:
            raise RequestError("questions is a non-empty object of question id -> question")
        return [(str(qid), so_row(str(qid), "request", "", request["state"], normalize_question(qid, q), None))
                for qid, q in qs.items()]

    def evaluate(self, request: dict) -> dict:
        t0 = time.perf_counter()
        pairs = self.rows(request)
        rows = [r for _, r in pairs]
        logits = self.scorer.score(rows, 0)
        answers = {}
        for (qid, r), lg in zip(pairs, logits):
            perm = permutation(r, 0)
            canon = np.zeros(len(r.options))
            canon[perm] = softmax(np.asarray(lg), self.temperature)
            answers[qid] = typed_answer(r, canon)
        n_in = sum(len(self.scorer._ids(self.scorer._prompt(r, 0))) for r in rows)
        return {"model": self.name, "answers": answers, "usage": {"input_tokens": n_in, "output_tokens": 0},
                "latency_ms": (time.perf_counter() - t0) * 1000}
