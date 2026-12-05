"""Exports the shared training split to a trainer's chat format for one print.

    python -m kai_decider.data.export --data out/v1 --print prints/kai-decider-30b-glimmer.yaml --out out/v1-glimmer
        [--replay replay.jsonl]

Each row becomes {"messages": [system, user, assistant=<letter>], **row_columns}. Options are shuffled per row
(seed `--seed`), and a row with an annotator distribution gets its letter drawn from it. Refuses to write if any
training row overlaps the locked eval fingerprints.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..prints import load_print
from ..render import render_messages
from .common import read_rows
from .split import assert_disjoint


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--print", dest="print_path", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--replay", type=Path, default=None, help="chat rows ({'messages': [...]}) trained whole")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    pc = load_print(a.print_path)
    rows = read_rows(a.data / "train.jsonl")
    assert_disjoint(rows, a.data / "lock.json")
    cols = pc.halo.get("row_columns", {}) or {}
    a.out.mkdir(parents=True, exist_ok=True)
    n = 0
    with (a.out / "train.jsonl").open("w") as f:
        for r in rows:
            msgs, _ = render_messages(r, a.seed, with_answer=True)
            f.write(json.dumps({"messages": msgs, **cols}, ensure_ascii=False) + "\n")
            n += 1
        if a.replay:
            for line in a.replay.open():
                if line.strip():
                    f.write(json.dumps({**json.loads(line), **cols}, ensure_ascii=False) + "\n")
                    n += 1
    (a.out / "export.json").write_text(json.dumps({"print": pc.name, "rows": n, "seed": a.seed,
                                                   "source_lock": json.loads((a.data / "lock.json").read_text())["files"]},
                                                  indent=1))
    print(f"wrote {n} rows to {a.out / 'train.jsonl'}")


if __name__ == "__main__":
    main()
