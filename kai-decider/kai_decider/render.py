"""Model-agnostic rendering of a decision row into chat messages.

Every print sees the same system prompt and user text; only its own chat template (from the print config) turns
the messages into tokens. The answer is one option label: A..Z, then the two-letter codes the print's vocabulary
holds as one token (answer_labels).
"""

from __future__ import annotations

import json
import string
from typing import Any

from .schema import MAX_OPTIONS, Row, permutation, sampled_answer

SYSTEM_PROMPT = (
    "You are a decision model. Read the state, the question and the options, then answer with the label of "
    "exactly one option. Output only that label."
)
TRIM = " \t\n\r"  # the characters trimmed off the state and the question, here and in the decision templates
BARE_NOUL = {"true": "The statement is true.", "false": "The statement is false."}  # a claim side with no description
LABEL_CODES = tuple(string.ascii_uppercase) + tuple(a + b for a in string.ascii_uppercase for b in string.ascii_uppercase)


def answer_labels(tok) -> list[str]:
    """The labels a print answers with, by option position: the codes A..Z then AA..ZZ that are one token of its
    vocabulary, at most MAX_OPTIONS. The list llama.cpp's granite-switch reader builds, also written to decision.json."""
    ids = tok(list(LABEL_CODES), add_special_tokens=False)["input_ids"]
    single = [(c, x[0]) for c, x in zip(LABEL_CODES, ids, strict=True) if len(x) == 1][:MAX_OPTIONS]
    labels = [c for c, _ in single]
    if labels[:26] != list(string.ascii_uppercase):
        raise ValueError("a print's vocabulary must hold each capital letter A..Z as one token")
    if len({t for _, t in single}) != len(single):
        raise ValueError("the answer labels are not distinct tokens")
    return labels


def content_text(x: Any) -> str:
    """A System One value as the model reads it: text as is, anything else as compact JSON."""
    return x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)


def state_text(state: Any) -> str:
    """A System One state as the model reads it: text as is, an object or array as JSON indented by one space."""
    return state if isinstance(state, str) else json.dumps(state, indent=1, ensure_ascii=False)


def typed_options(question: dict) -> tuple[list[str], list[str]]:
    """(answer keys, option texts) of a System One question, in the order the decision runtimes show them: a score's
    levels as their own text, lowest first; a claim as "true: ..." then "false: ..."; a choice's options as
    "key: description", or the key alone, in request order."""
    kind, crit = question["type"], question.get("criteria")
    if kind == "score":
        return [str(i) for i in range(len(crit))], [content_text(x) for x in crit]
    if kind == "noul":
        crit = crit or {}
        return ["true", "false"], [f"{k}: {content_text(crit[k]) if crit.get(k) else BARE_NOUL[k]}" for k in ("true", "false")]
    return [str(k) for k in crit], [f"{k}: {content_text(v)}" if v else str(k) for k, v in crit.items()]


def render_user(row: Row, perm: list[int], labels: list[str]) -> str:
    if len(perm) > len(labels):
        raise ValueError(f"{row.id}: {len(perm)} options, the print answers with {len(labels)} labels")
    lines = [f"{labels[k]}. {row.options[i]}" for k, i in enumerate(perm)]
    return (
        f"## State\n{row.state.strip(TRIM)}\n\n"
        f"## Question\n{row.question.strip(TRIM)}\n\n"
        f"## Options\n" + "\n".join(lines) + "\n\nAnswer with one label."
    )


def render_messages(row: Row, seed: int, with_answer: bool, labels: list[str]) -> tuple[list[dict[str, str]], list[int]]:
    """Messages for one row at one shuffle seed, and the permutation used (position -> canonical index)."""
    perm = permutation(row, seed)
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": render_user(row, perm, labels)}]
    if with_answer:
        target = sampled_answer(row, seed)
        msgs.append({"role": "assistant", "content": labels[perm.index(target)]})
    return msgs, perm
