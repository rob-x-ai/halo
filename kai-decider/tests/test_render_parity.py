"""Training and serving render the same prompt.

The trainer renders an exported example with Halo's pinned template and the print's row columns; the runtimes render
the print's eval frame (decision_files.chat_frame) around the user text. For every row, the training text must be the
serving prompt followed by the answer label and the end of the turn, and nothing else; in tokens, the serving prompt's
tokens followed by the one token the runtimes read for that label.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from kai_decider.data.common import read_rows
from kai_decider.decision_files import chat_frame
from kai_decider.prints import load_print
from kai_decider.render import answer_labels, render_messages, render_user
from kai_decider.schema import Row

ROOT = Path(__file__).resolve().parent.parent
PRINTS = sorted(p for p in (ROOT / "prints").glob("*.yaml") if not p.name.startswith("._"))
HALO = ROOT.parent
DATA = ROOT.parents[1] / "data"


@pytest.mark.parametrize("print_path", PRINTS, ids=lambda p: p.stem)
def test_training_text_is_serving_prompt_plus_letter(print_path):
    pc = load_print(print_path)
    tok = AutoTokenizer.from_pretrained(pc.hub_id, revision=pc.revision)
    halo_template = (HALO / pc.halo["chat_template"]).read_text()
    cols = pc.halo.get("row_columns", {}) or {}
    prefix, suffix = chat_frame(pc, tok)
    labels = answer_labels(tok)
    rows = []
    for p in sorted((DATA / "synth-smoke").glob("*.jsonl")) + [DATA / "v0-programmatic" / "test.jsonl"]:
        if p.exists() and not p.name.startswith("._"):
            rows += read_rows(p)
    assert rows, "no rows to check"
    wide = [Row(id=f"wide-{n}", family="typed", subtask="choice", state="{}", question=f"Classify:\nitem {n}",
                options=[f"option_{i}: intent_{i}" for i in range(n)], answer=n - 1, group=f"wide-{n}", source="t",
                license="n/a", label_method="constructed") for n in (27, 53, 151, 255)]
    label_id = dict(zip(labels, (x[0] for x in tok(labels, add_special_tokens=False)["input_ids"]), strict=True))
    # what closes an assistant turn (after a user turn: Qwen3.8's template refuses a conversation without one)
    end = tok.apply_chat_template([{"role": "user", "content": "q"}, {"role": "assistant", "content": "A"}],
                                  chat_template=halo_template, tokenize=False, **cols).split("A")[-1]
    for r in random.Random(0).sample(rows, min(400, len(rows))) + wide:
        for seed in (0, 1):
            msgs, perm = render_messages(r, seed, with_answer=True, labels=labels)
            train = tok.apply_chat_template(msgs, chat_template=halo_template, tokenize=False, **cols)
            serve = prefix + render_user(r, perm, labels) + suffix
            assert train == serve + msgs[-1]["content"] + end, r.id
            ids, serve_ids = tok(train, add_special_tokens=False)["input_ids"], tok(serve, add_special_tokens=False)["input_ids"]
            assert ids[:len(serve_ids)] == serve_ids and ids[len(serve_ids)] == label_id[msgs[-1]["content"]], r.id
