"""The one row schema every KAI Decider print trains and is scored on.

A row is one decision: a state, a question, and a fixed list of options, one of which is right. Rows never store
answer labels: labels are assigned when a row is rendered, after the options are shuffled (unless the row is ordinal
or keyed), so no position or label is baked into the data.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass, field
from typing import Any

CORE_FAMILIES = ("tool_gating", "policy_verdict", "policy_severity", "routing")  # the decision_score families
# typed: System One questions (score / choice / noul over a JSON record), trained on and reported on their own
# typed_public: the same question types over public tasks, gold labels (tasksource recasts)
FAMILIES = CORE_FAMILIES + ("typed", "typed_public")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
MAX_OPTIONS = 255  # the most options a System One choice takes (llama.cpp's label readers, the Decision Index)
LABEL_METHODS = ("gold", "programmatic", "constructed")
QUESTION_TYPES = ("noul", "choice", "score")  # System One's question types
# The dataset is drawn once: every random choice the build and the training export make (a row's wording, its option
# order, the draw of a soft label) is keyed by the row's key and DRAW, so a rebuild gives the same bytes.
DRAW = 0


@dataclass
class Row:
    id: str
    family: str
    subtask: str
    state: str
    question: str
    options: list[str]
    answer: int  # index into options, canonical order
    group: str  # holdout unit: rows sharing a group always land in the same split
    source: str
    license: str
    label_method: str
    pair_id: str | None = None  # rows of one minimal pair share it and differ in one decisive detail
    ordinal: bool = False  # options are an ordered scale: never shuffled
    keyed: bool = False  # options carry keys tied to their position (A: ..., option_0: ...): shuffled once, when built
    label_dist: list[float] | None = None  # annotator distribution over options, when the source has one
    meta: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Row:
        return cls(**d)


def validate(row: Row) -> None:
    """Raises ValueError naming the first broken invariant."""
    if row.family not in FAMILIES:
        raise ValueError(f"{row.id}: unknown family {row.family!r}")
    if row.label_method not in LABEL_METHODS:
        raise ValueError(f"{row.id}: unknown label_method {row.label_method!r}")
    if not 2 <= len(row.options) <= MAX_OPTIONS:
        raise ValueError(f"{row.id}: {len(row.options)} options, need 2..{MAX_OPTIONS}")
    if len(set(o.strip().lower() for o in row.options)) != len(row.options):
        raise ValueError(f"{row.id}: duplicate options")
    if not 0 <= row.answer < len(row.options):
        raise ValueError(f"{row.id}: answer {row.answer} out of range")
    if not row.question.strip() or (not row.state.strip() and row.family not in ("typed", "typed_public")):
        raise ValueError(f"{row.id}: empty question, or empty state outside the typed families")
    if row.label_dist is not None:
        if len(row.label_dist) != len(row.options) or abs(sum(row.label_dist) - 1.0) > 1e-6:
            raise ValueError(f"{row.id}: label_dist must be a distribution over the options")


def question_type(row: Row) -> str:
    """The System One question type a row is served as: typed rows and benchmark rows carry it in their subtask or
    family; the core families are choices, the ordinal one a score."""
    for t in QUESTION_TYPES:
        if row.subtask in (f"typed_{t}", f"ts_{t}") or row.family in (f"so_{t}", f"td_{t}"):
            return t
    return "score" if row.ordinal else "choice"


def stable_int(*parts: object) -> int:
    h = hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "big")


def permutation(row: Row, seed: int) -> list[int]:
    """perm[k] = canonical index of the option shown at position k. Identity for ordinal and keyed rows."""
    order = list(range(len(row.options)))
    if not (row.ordinal or row.keyed):
        random.Random(stable_int(row.id, seed)).shuffle(order)
    return order


def sampled_answer(row: Row, seed: int) -> int:
    """The training target: the gold answer, or a draw from label_dist where annotators disagreed.

    In expectation over the draw, a drawn label's cross-entropy equals the soft-label cross-entropy, which
    is how calibration is learned from the data without changing the trainer's loss.
    """
    if row.label_dist is None:
        return row.answer
    r = random.Random(stable_int(row.id, "label", seed)).random()
    acc = 0.0
    for i, p in enumerate(row.label_dist):
        acc += p
        if r < acc:
            return i
    return row.answer
