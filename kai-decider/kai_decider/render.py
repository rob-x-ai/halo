"""Model-agnostic rendering of a decision row into chat messages.

Every print sees the same system prompt and user text; only its own chat template (from the print config) turns
the messages into tokens. The answer is one option letter.
"""

from __future__ import annotations

import json
from typing import Any

from .schema import LETTERS, Row, permutation, sampled_answer

SYSTEM_PROMPT = (
    "You are a decision model. Read the state, the question and the options, then answer with the letter of "
    "exactly one option. Output only that letter."
)
TRIM = " \t\n\r"  # the characters trimmed off the state and the question, here and in the decision templates
BARE_NOUL = {"true": "The statement is true.", "false": "The statement is false."}  # a claim side with no description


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


def render_user(row: Row, perm: list[int]) -> str:
    lines = [f"{LETTERS[k]}. {row.options[i]}" for k, i in enumerate(perm)]
    return (
        f"## State\n{row.state.strip(TRIM)}\n\n"
        f"## Question\n{row.question.strip(TRIM)}\n\n"
        f"## Options\n" + "\n".join(lines) + "\n\nAnswer with one letter."
    )


def render_messages(row: Row, seed: int, with_answer: bool) -> tuple[list[dict[str, str]], list[int]]:
    """Messages for one row at one shuffle seed, and the permutation used (position -> canonical index)."""
    perm = permutation(row, seed)
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": render_user(row, perm)}]
    if with_answer:
        target = sampled_answer(row, seed)
        msgs.append({"role": "assistant", "content": LETTERS[perm.index(target)]})
    return msgs, perm
