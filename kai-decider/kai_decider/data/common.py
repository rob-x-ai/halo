"""Shared helpers for the data builders."""

from __future__ import annotations

import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Iterable

from ..schema import Row, stable_int, validate


def rng_for(*parts: object) -> random.Random:
    return random.Random(stable_int(*parts))


def pick(rng: random.Random, xs: list):
    return xs[rng.randrange(len(xs))]


def norm_text(s: str) -> str:
    """The letters and digits of `s`, in any script, case-folded and single-spaced: what dedup compares."""
    return re.sub(r"[\W_]+", " ", unicodedata.normalize("NFKC", s).casefold()).strip()


def write_rows(rows: Iterable[Row], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as f:
        for r in rows:
            validate(r)
            f.write(json.dumps(r.to_json(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_rows(path: Path) -> list[Row]:
    with path.open() as f:
        return [Row.from_json(json.loads(line)) for line in f if line.strip()]


def compact_json(x) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(", ", ": "))
