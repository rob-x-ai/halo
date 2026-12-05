"""Exports the shared training split to a trainer's chat format for one print.

    python -m kai_decider.data.export --data out/v1 --print prints/kai-decider-30b-glimmer.yaml --out out/v1-glimmer
        [--replay replay.jsonl]

Each row becomes {"messages": [system, user, assistant=<letter>], **row_columns}. Options are shuffled per row
(seed `--seed`), and a row with an annotator distribution gets its letter drawn from it. Refuses to write if any
training row overlaps the locked eval fingerprints.

Every example is rendered with the training chat template (the print's Halo template, with the row columns as
template arguments) and tokenized with the base model's tokenizer; an example longer than --max-tokens would be cut
by the trainer, so it is dropped and counted, as is a row whose text spells one of the tokenizer's control tokens.
export.json records the drops, the token lengths and the answer letters.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from ..prints import load_print
from ..render import answer_labels, render_messages
from .common import read_rows
from .split import assert_disjoint

HALO_ROOT = Path(__file__).resolve().parents[3]  # the Halo checkout this kai-decider folder lives in


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--print", dest="print_path", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--replay", type=Path, default=None, help="chat rows ({'messages': [...]}) trained whole")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=8192, help="the trainer's max_length")
    a = ap.parse_args()

    pc = load_print(a.print_path)
    rows = read_rows(a.data / "train.jsonl")
    assert_disjoint(rows, a.data / "lock.json")
    cols = pc.halo.get("row_columns", {}) or {}
    tok = AutoTokenizer.from_pretrained(pc.hub_id, revision=pc.revision)
    template = (HALO_ROOT / pc.halo["chat_template"]).read_text()
    labels = answer_labels(tok)
    a.out.mkdir(parents=True, exist_ok=True)
    # Text that spells a control token is read differently by the runtimes (transformers encodes it as text, llama.cpp
    # as the token), so no training row may contain one.
    specials = sorted({t.content for t in tok.added_tokens_decoder.values() if t.special}, key=len, reverse=True)
    control = re.compile("|".join(re.escape(t) for t in specials))

    def n_tokens(msgs: list[dict]) -> int:
        text = tok.apply_chat_template(msgs, chat_template=template, tokenize=False, **cols)
        return len(tok(text, add_special_tokens=False)["input_ids"])

    n, n_replay, lengths, too_long, with_control, letters = 0, 0, [], Counter(), Counter(), Counter()
    with (a.out / "train.jsonl").open("w") as f:
        for r in rows:
            if control.search("\x1f".join([r.state, r.question, *r.options])):
                with_control[r.family] += 1
                continue
            msgs, _ = render_messages(r, a.seed, with_answer=True, labels=labels)
            n_tok = n_tokens(msgs)
            if n_tok > a.max_tokens:
                too_long[r.family] += 1
                continue
            lengths.append(n_tok)
            letters[f"{r.family}/{len(r.options)}/{msgs[-1]['content']}"] += 1
            f.write(json.dumps({"messages": msgs, **cols}, ensure_ascii=False) + "\n")
            n += 1
        if a.replay:
            for line in a.replay.open():
                if line.strip():
                    ex = json.loads(line)
                    if n_tokens(ex["messages"]) > a.max_tokens:
                        too_long["replay"] += 1
                        continue
                    f.write(json.dumps({**ex, **cols}, ensure_ascii=False) + "\n")
                    n_replay += 1
    q = np.percentile(lengths, [50, 95, 99, 100]).tolist() if lengths else []
    (a.out / "export.json").write_text(json.dumps({"print": pc.name, "rows": n, "replay_rows": n_replay, "seed": a.seed,
                                                   "max_tokens": a.max_tokens, "labels": labels, "dropped_too_long": dict(too_long),
                                                   "dropped_control_tokens": dict(with_control),
                                                   "tokens_p50_p95_p99_max": q, "answer_letters": dict(sorted(letters.items())),
                                                   "source_lock": json.loads((a.data / "lock.json").read_text())["files"]},
                                                  indent=1))
    print(json.dumps({"rows": n, "replay_rows": n_replay, "dropped_too_long": dict(too_long),
                      "dropped_control_tokens": dict(with_control), "tokens_p50_p95_p99_max": q}))
    print(f"wrote {n + n_replay} examples to {a.out / 'train.jsonl'}")


if __name__ == "__main__":
    main()
