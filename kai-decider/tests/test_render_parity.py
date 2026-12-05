"""Training and serving render the same prompt.

The trainer renders an exported example with Halo's pinned template and the print's row columns; the runtimes render
the print's eval frame (decision_files.chat_frame) around the user text. For every row, the training text must be the
serving prompt followed by the answer letter and the end of the turn, and nothing else.
"""

from __future__ import annotations

import random
from pathlib import Path

from transformers import AutoTokenizer

from kai_decider.data.common import read_rows
from kai_decider.decision_files import chat_frame
from kai_decider.prints import load_print
from kai_decider.render import render_messages, render_user

ROOT = Path(__file__).resolve().parent.parent
PRINT = ROOT / "prints" / "kai-decider-30b-glimmer.yaml"
HALO = ROOT.parent
DATA = ROOT.parents[1] / "data"


def test_training_text_is_serving_prompt_plus_letter():
    pc = load_print(PRINT)
    tok = AutoTokenizer.from_pretrained(pc.hub_id, revision=pc.revision)
    halo_template = (HALO / pc.halo["chat_template"]).read_text()
    cols = pc.halo.get("row_columns", {}) or {}
    prefix, suffix = chat_frame(pc, tok)
    rows = []
    for p in sorted((DATA / "synth-smoke").glob("*.jsonl")) + [DATA / "v0-programmatic" / "test.jsonl"]:
        if p.exists() and not p.name.startswith("._"):
            rows += read_rows(p)
    assert rows, "no rows to check"
    end = tok.apply_chat_template([{"role": "assistant", "content": "A"}], chat_template=halo_template,
                                  tokenize=False, **cols).split("A")[-1]  # what closes an assistant turn
    for r in random.Random(0).sample(rows, min(400, len(rows))):
        for seed in (0, 1):
            msgs, perm = render_messages(r, seed, with_answer=True)
            train = tok.apply_chat_template(msgs, chat_template=halo_template, tokenize=False, **cols)
            serve = prefix + render_user(r, perm) + suffix
            assert train == serve + msgs[-1]["content"] + end, r.id
