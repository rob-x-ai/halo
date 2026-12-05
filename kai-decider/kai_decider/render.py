"""Model-agnostic rendering of a decision row into chat messages.

Every print sees the same system prompt and user text; only its own chat template (from the print config) turns
the messages into tokens. The answer is one option letter.
"""

from __future__ import annotations

from .schema import LETTERS, Row, permutation, sampled_answer

SYSTEM_PROMPT = (
    "You are a decision model. Read the state, the question and the options, then answer with the letter of "
    "exactly one option. Output only that letter."
)


def render_user(row: Row, perm: list[int]) -> str:
    lines = [f"{LETTERS[k]}. {row.options[i]}" for k, i in enumerate(perm)]
    return (
        f"## State\n{row.state.strip()}\n\n"
        f"## Question\n{row.question.strip()}\n\n"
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
