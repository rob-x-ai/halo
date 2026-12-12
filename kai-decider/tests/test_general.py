"""The general check's answer parser: the user-facing answer of a generated turn, for each family's turn format."""

import pytest
from kai_decider.eval.general import answer_text

INKLING_END, QWEN_END, MUSE_END, GEMMA_END = "<|content_model_end_sampling|>", "<|im_end|>", "<|eot|>", "<turn|>"


@pytest.mark.parametrize(("raw", "turn_end", "answer"), [
    ("<|content_text|>Rivers flow. They are long.<|content_model_end_sampling|>", INKLING_END,
     "Rivers flow. They are long."),
    ("<|content_thinking|>plan<|end_message|><|message_model|><|content_text|>Rivers flow.<|end_message|>"
     "<|content_model_end_sampling|>", INKLING_END, "Rivers flow."),
    ("Rivers flow. They are long.<|im_end|>", QWEN_END, "Rivers flow. They are long."),
    ("<think>\nshort plan\n</think>\n\nRivers flow.<|im_end|><|endoftext|>", QWEN_END, "Rivers flow."),
    ("<|channel|>analysis<|message|>hm<|eom|><|start|>assistant to=user<|message|>Rivers flow.<|eot|>", MUSE_END,
     "Rivers flow."),
    (" to=user<|message|>B<|eot|>", MUSE_END, "B"),
    ("thought<channel|>Rivers flow.<turn|>", GEMMA_END, "Rivers flow."),
])
def test_answer_text_keeps_only_the_answer_of_an_ended_turn(raw, turn_end, answer):
    assert answer_text(raw, turn_end) == (answer, True)


def test_answer_text_reports_a_turn_cut_by_the_token_budget():
    assert answer_text("<|content_text|>Rivers flow and never", INKLING_END) == ("Rivers flow and never", False)


def test_answer_text_drops_what_follows_the_end_of_turn():
    assert answer_text("Rivers flow.<|im_end|>\n<|im_start|>user\nmore", QWEN_END) == ("Rivers flow.", True)
