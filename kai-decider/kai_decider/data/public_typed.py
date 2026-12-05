"""Typed decisions from public tasks: tasksource/tasksource-jev-typed-decisions (pinned), gold labels only.

Each row there is one System One question (choice, noul or score) over a state, recast from a public dataset's own
annotation; `target` holds the label, or the annotator distribution where there is one. Kept: rows whose source terms
the release classifies as commercial use, in the natural variants (the direct question and its paraphrase, a
permuted option order, a paired-text layout, a label check); dropped: packed rows (counting questions over several
items). At most PER_SOURCE rows per source, so hundreds of tasks share the budget instead of a few large ones, and
WIDE_PER_SOURCE more of a source's rows with more options than A..Z (BANKING77, CLINC, LEDGAR...: the two-letter labels).

A share of the choice and noul rows is written in the flat layout (_flat): the request carries everything in its
instructions over an empty state, and a choice's options are keyed by position, as in the Decision Index's requests.

The shards are read from a local copy (data/raw/tasksource/train-*.parquet, downloaded at REVISION).
"""

from __future__ import annotations

import dataclasses
import random
from pathlib import Path

import numpy as np

from ..render import typed_options
from ..schema import MAX_OPTIONS, Row, stable_int
from .common import rng_for

REPO, REVISION = "tasksource/tasksource-jev-typed-decisions", "8df2e5c9a33f19a2c2b8febf291c3acb0a91a8a8"
KEEP_VARIANTS = {"direct", "label_verification", "paired_text_format", "instruction_paraphrase", "criteria_permutation"}
PER_SOURCE = 1000
WIDE_PER_SOURCE = 600
FLAT_PERCENT = 35
STATE_QUESTIONS = ("Which of the supplied criteria best matches the state?", "Select the label that best applies to the state.",
                   "Choose the most appropriate category for the state.", "Choose the criterion that best describes the state.")


def _flat(row: Row, rng: random.Random) -> Row:
    """`row` as a request that carries everything in its instructions: an empty state ({} or ""), the text after the
    question, and a choice's options keyed by position (A, B, ..., or option_0, option_1, ... past 26 options) in an
    order drawn here."""
    q = row.question.replace("the state", "the text below") if row.question in STATE_QUESTIONS else row.question
    flat = dataclasses.replace(row, state="{}" if rng.random() < 0.8 else "", question=f"{q}\n{row.state}",
                               meta={**row.meta, "layout": "flat"})
    if row.subtask != "ts_choice":
        return flat
    n = len(row.options)
    order = rng.sample(range(n), n)
    keys = [chr(65 + i) for i in range(n)] if n <= 26 else [f"option_{i}" for i in range(n)]
    return dataclasses.replace(flat, options=[f"{k}: {row.options[j]}" for k, j in zip(keys, order, strict=True)],
                               answer=order.index(row.answer), keyed=True,
                               label_dist=[row.label_dist[j] for j in order] if row.label_dist else None)


def rows(raw_dir: Path, seed: int = 0, per_source: int = PER_SOURCE) -> list[Row]:
    import pandas as pd

    files = sorted(p for p in raw_dir.glob("train-*.parquet") if not p.name.startswith("._"))
    if not files:
        return []
    cols = ["id", "state", "kind", "options", "target", "question", "source", "variant", "group_id", "license", "license_use"]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    df = df[(df.license_use == "commercial") & df.variant.isin(KEEP_VARIANTS)].sample(frac=1.0, random_state=seed)
    wide = df.options.map(lambda o: o is not None and len(o) > 26)
    df = pd.concat([df[~wide].groupby("source", sort=False).head(per_source),
                    df[wide].groupby("source", sort=False).head(WIDE_PER_SOURCE)])
    out = []
    for r in df.itertuples(index=False):
        target = [float(x) for x in r.target]
        if r.kind == "noul":
            if len(target) != 1:
                continue
            opts, dist = typed_options({"type": "noul"})[1], [target[0], 1.0 - target[0]]
        else:
            opts, dist = [str(o) for o in r.options], target
        if not 2 <= len(opts) <= MAX_OPTIONS or len(dist) != len(opts) or len({o.strip().lower() for o in opts}) != len(opts):
            continue
        s = sum(dist)
        if s <= 0 or not str(r.state).strip() or not str(r.question).strip():
            continue
        dist = [d / s for d in dist]
        row = Row(id=f"ts-{r.id}", family="typed_public", subtask=f"ts_{r.kind}", state=str(r.state),
                  question=str(r.question), options=opts, answer=int(np.argmax(dist)), group=str(r.group_id or r.id),
                  source=REPO, license=str(r.license), label_method="gold", ordinal=r.kind == "score",
                  label_dist=dist if max(dist) < 0.999 else None,
                  meta={"ts_source": r.source, "variant": r.variant, "dedup_text": f"{r.question}\n{r.state}"})
        if r.kind != "score" and stable_int("flat", r.id) % 100 < FLAT_PERCENT:
            row = _flat(row, rng_for("flat", r.id, seed))
        out.append(row)
    return out
