"""The decision templates give the runtimes the exact prompt the print trains on.

transformers: the token ids of `transformers.decision.prepare_inputs` (the code of `pipeline("decision")`) equal the
token ids of the training render. llama.cpp: the template, run on the inputs granite-switch gives it, renders the
training text. Needs the print's tokenizer (cached or downloadable) and the cached public benchmarks.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
from transformers import AutoTokenizer
from transformers.decision import DecisionConfig
from transformers.decision.template_utils import prepare_inputs
from transformers.utils.chat_template_utils import _compile_jinja_template

from kai_decider.decision_files import chat_frame, decision_config, template
from kai_decider.eval import systemone as so
from kai_decider.prints import load_print
from kai_decider.render import answer_labels, render_user
from kai_decider.schema import Row

PRINTS = sorted(p for p in (Path(__file__).resolve().parent.parent / "prints").glob("*.yaml") if not p.name.startswith("._"))

HAND_MADE = [
    {"state": "  Ticket 4411: the customer was charged twice.\n\n", "questions": {
        "refund": {"type": "noul", "instructions": " Is a refund requested? "},
        "half": {"type": "noul", "instructions": "Is it urgent?", "criteria": {"true": "Must be handled today"}},
        "obj": {"type": "noul", "instructions": "Fraud?", "criteria": {"true": {"signals": ["chargeback"]}, "false": "no"}},
    }},
    {"state": {"invoice": {"vendor": "Société Générale — Zürich", "total": 1250.0, "lines": [], "tags": {},
                           "paid": False, "ratio": 1e-7, "count": 3, "note": None, "quote": "say \"hi\"\\ok\t"}},
     "questions": {
         "status": {"type": "choice", "instructions": "What is the invoice status?",
                    "criteria": {"paid": "Invoice is paid.", "overdue": None, "draft": "", "odd": {"x": [1, 2]}}},
         "urgency": {"type": "score", "instructions": "How urgent?",
                     "criteria": ["Can wait", "This week", "Today", "Now", "a", "b", "c", "d", "e", "f"]},
         "structured": {"type": "choice", "instructions": {"task": "pick", "n": 2}, "criteria": {"a": None, "b": None}},
     }},
    {"state": ["first item", {"k": "v"}, 2], "questions": {"lvl": {"type": "score", "instructions": "Level?",
                                                                     "criteria": ["low", "high"]}}},
    # past A..Z: the two-letter labels, up to the 255 a choice takes; the Decision Index's empty state and keys
    {"state": {}, "questions": {
        f"wide{n}": {"type": "choice", "instructions": f"Classify the intent of this request:\nitem {n}",
                     "criteria": {f"option_{i}": f"intent_{i}" if i % 7 else None for i in range(n)}}
        for n in (27, 53, 151, 255)}},
    {"state": "", "questions": {"empty": {"type": "choice", "instructions": "Which edit is funnier?\nthe cat sat",
                                          "criteria": {"A": "the dog sat", "B": "the cat ran"}},
                                "claim": {"type": "noul", "instructions": "Is it a cat?"}}},
]


@pytest.fixture(scope="module", params=PRINTS, ids=lambda p: p.stem)
def print_and_tok(request):
    pc = load_print(request.param)
    return pc, AutoTokenizer.from_pretrained(pc.hub_id, revision=pc.revision)


def _rows(request: dict) -> list[Row]:
    return [so.so_row(qid, "t", "t", request["state"], q, None) for qid, q in request["questions"].items()]


def _requests() -> list[dict]:
    rng = random.Random(0)
    reqs = list(HAND_MADE)
    for load in (so.load_typed_decisions, so.load_opendecisions, so.load_jevbench):
        rows = load(None)
        for r in rng.sample(rows, min(120, len(rows))):
            st = r.meta["so"]["state"]
            reqs.append({"state": r.state if st is None else st, "questions": {r.id: r.meta["so"]["question"]}})
    return reqs


def test_transformers_pipeline_ids_equal_training_ids(print_and_tok):
    pc, tok = print_and_tok
    labels = answer_labels(tok)
    cfg = DecisionConfig(**{**decision_config(labels), "chat_template": template(pc, tok, "transformers")})
    prefix, suffix = chat_frame(pc, tok)
    n = 0
    for req in _requests():
        prompts = prepare_inputs(cfg, json.loads(json.dumps(req)), tok)
        for (inputs, _), row in zip(prompts, _rows(req)):
            want = tok(prefix + render_user(row, list(range(len(row.options))), labels) + suffix,
                       add_special_tokens=False)["input_ids"]
            got = inputs["input_ids"][0].tolist()
            assert got == want, f"{row.id}: transformers prompt differs from the training render"
            assert int(inputs["marks"][-1]) == len(want), "the read is not at the end of the prompt"
            n += 1
    assert n > 300


def test_llamacpp_template_renders_training_text(print_and_tok):
    pc, tok = print_and_tok
    labels = answer_labels(tok)
    tmpl = _compile_jinja_template(template(pc, tok, "llama.cpp"))
    prefix, suffix = chat_frame(pc, tok)
    for req in _requests():
        for (qid, q), row in zip(req["questions"].items(), _rows(req)):
            nq = row.meta["so"]["question"]
            crit = nq.get("criteria")
            if nq["type"] == "noul":  # granite-switch: true first, a missing description is null
                options = [{"key": k, "description": (crit or {}).get(k)} for k in ("true", "false")]
            elif nq["type"] == "score":
                options = [{"key": str(i), "description": x} for i, x in enumerate(crit)]
            else:
                options = [{"key": k, "description": v} for k, v in crit.items()]
            options = [{**o, "label": labels[i]} for i, o in enumerate(options)]
            text = tmpl.render(id=qid, type=nq["type"], instructions=q.get("instructions"), state=req["state"],
                               options=options, images=[])
            assert text == prefix + render_user(row, list(range(len(row.options))), labels) + suffix, qid


def test_labels_match_llamacpp_granite_switch(print_and_tok):
    """The label list llama.cpp builds for granite-switch (server-decision.cpp at b12973): A..Z then AA..ZZ, the codes
    that tokenize (no special tokens parsed) to one token, at most 255."""
    _, tok = print_and_tok
    codes = [chr(a) for a in range(65, 91)] + [chr(a) + chr(b) for a in range(65, 91) for b in range(65, 91)]
    want = [c for c in codes if len(tok.encode(c, add_special_tokens=False)) == 1][:255]
    assert answer_labels(tok) == want
    assert len(want) == 255, "this print answers fewer options than a System One choice takes"


def test_synth_json_states_reload_to_the_same_text():
    """A typed training state is the record a caller would send: parsed and rendered again, it is the same text."""
    path = Path(__file__).resolve().parents[3] / "data" / "synth-smoke" / "typed.jsonl"
    if not path.exists():
        pytest.skip("no synth sample")
    for line in path.read_text().splitlines():
        row = json.loads(line)
        assert json.dumps(json.loads(row["state"]), indent=1, ensure_ascii=False) == row["state"]
