"""Typed decisions from public tasks: tasksource/tasksource-jev-typed-decisions (pinned), gold labels only.

Each row there is one System One question (choice, noul or score) over a state, recast from a public dataset's own
annotation; `target` holds the label, or the annotator distribution where there is one. Kept: rows whose source terms
the release classifies as commercial use, in the natural variants (the direct question and its paraphrase, a
permuted option order, a paired-text layout, a label check); dropped: packed rows (counting questions over several
items). At most PER_SOURCE rows per source, so hundreds of tasks share the budget instead of a few large ones.

The shards are read from a local copy (data/raw/tasksource/train-*.parquet, downloaded at REVISION).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..schema import LETTERS, Row

REPO, REVISION = "tasksource/tasksource-jev-typed-decisions", "8df2e5c9a33f19a2c2b8febf291c3acb0a91a8a8"
KEEP_VARIANTS = {"direct", "label_verification", "paired_text_format", "instruction_paraphrase", "criteria_permutation"}
PER_SOURCE = 80
BARE_NOUL = ["true: The statement is true.", "false: The statement is false."]  # the typed rows' claim rendering


def rows(raw_dir: Path, seed: int = 0, per_source: int = PER_SOURCE) -> list[Row]:
    import pandas as pd

    files = sorted(p for p in raw_dir.glob("train-*.parquet") if not p.name.startswith("._"))
    if not files:
        return []
    cols = ["id", "state", "kind", "options", "target", "question", "source", "variant", "group_id", "license", "license_use"]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    df = df[(df.license_use == "commercial") & df.variant.isin(KEEP_VARIANTS)]
    df = df.sample(frac=1.0, random_state=seed).groupby("source", sort=False).head(per_source)
    out = []
    for r in df.itertuples(index=False):
        target = [float(x) for x in r.target]
        if r.kind == "noul":
            if len(target) != 1:
                continue
            opts, dist = list(BARE_NOUL), [target[0], 1.0 - target[0]]
        else:
            opts, dist = [str(o) for o in r.options], target
        if not 2 <= len(opts) <= len(LETTERS) or len(dist) != len(opts) or len({o.strip().lower() for o in opts}) != len(opts):
            continue
        s = sum(dist)
        if s <= 0 or not str(r.state).strip() or not str(r.question).strip():
            continue
        dist = [d / s for d in dist]
        out.append(Row(id=f"ts-{r.id}", family="typed_public", subtask=f"ts_{r.kind}", state=str(r.state),
                       question=str(r.question), options=opts, answer=int(np.argmax(dist)), group=str(r.group_id or r.id),
                       source=REPO, license=str(r.license), label_method="gold", ordinal=r.kind == "score",
                       label_dist=dist if max(dist) < 0.999 else None,
                       meta={"ts_source": r.source, "variant": r.variant, "dedup_text": f"{r.question}\n{r.state}"}))
    return out
