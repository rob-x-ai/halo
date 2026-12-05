"""The System One answer schema, checked against the worked examples in TypeSafe's documentation."""

import numpy as np
import pytest

from kai_decider.engine import RequestError, normalize_question, typed_answer
from kai_decider.eval.systemone import so_row


def _row(q):
    return so_row("q", "request", "", {"ticket": 1}, normalize_question("q", q), None)


def test_choice_confidence_matches_docs():
    r = _row({"type": "choice", "instructions": "Team?", "criteria": {"a": "A", "b": "B", "c": "C"}})
    ans = typed_answer(r, np.array([0.35, 0.11, 0.54]))
    assert ans["choice"] == "c"
    assert ans["confidence"] == pytest.approx(0.31, abs=0.005)
    assert set(ans["probabilities"]) == {"a", "b", "c"}


def test_score_confidence_and_expected_level_match_docs():
    r = _row({"type": "score", "instructions": "How urgent?", "criteria": ["low", "medium", "high"]})
    ans = typed_answer(r, np.array([0.0, 0.52, 0.48]))
    assert ans["confidence"] == pytest.approx(0.28, abs=0.005)
    assert ans["score"] == pytest.approx(1.48)
    assert ans["legend"] == {"0": "low", "1": "medium", "2": "high"}


def test_noul_is_probability_of_true_with_or_without_criteria():
    for q in ({"type": "noul", "instructions": "It is urgent."},
              {"type": "noul", "instructions": "It is urgent.", "criteria": {"true": "urgent"}}):
        r = _row(q)
        assert r.meta["so"]["keys"] == ["true", "false"]
        assert typed_answer(r, np.array([0.8, 0.2])) == {"type": "noul", "noul": pytest.approx(0.8)}


def test_scores_never_shuffle_and_bad_requests_say_why():
    r = _row({"type": "score", "instructions": "Level?", "criteria": ["a", "b", "c", "d"]})
    assert r.ordinal
    with pytest.raises(RequestError):
        normalize_question("q", {"type": "box", "instructions": "x"})
    with pytest.raises(RequestError):
        normalize_question("q", {"type": "choice", "instructions": "x", "criteria": {"only": None}})
