"""The slice accuracies and the bootstrap interval are read from eval outputs: averaged over runs, counted as the
decision score counts, restricted to flagged rows, and resampled by split group with both models on one resample."""

from __future__ import annotations

import json

import pytest
from kai_decider.eval.slices import absent_slices, gain_interval, row_scores

FAMILIES = ("tool_gating", "policy_verdict", "policy_severity", "routing")


def _item(rid, family, answer, top, n=9, meta=None):
    probs = [0.0] * n
    probs[top] = 1.0
    return {"id": rid, "family": family, "answer": answer, "probs": probs, "meta": meta or {}}


def _run(tmp_path, name, items):
    path = tmp_path / name
    path.write_text(json.dumps({"items": items}))
    return path


def test_row_scores_average_the_runs_and_count_severity_within_one_level(tmp_path):
    a = _run(tmp_path, "a.json", [_item("s", "policy_severity", 4, 5), _item("t", "tool_gating", 0, 0)])
    b = _run(tmp_path, "b.json", [_item("s", "policy_severity", 4, 6), _item("t", "tool_gating", 0, 1)])
    rows = row_scores([a, b])
    assert rows["s"]["right"] == 0.0 and rows["s"]["counted"] == 0.5  # one level off counts, two do not
    assert rows["t"]["right"] == rows["t"]["counted"] == 0.5


def test_row_scores_refuse_runs_of_different_rows(tmp_path):
    a = _run(tmp_path, "a.json", [_item("x", "routing", 0, 0)])
    b = _run(tmp_path, "b.json", [_item("y", "routing", 0, 0)])
    with pytest.raises(ValueError, match="other rows"):
        row_scores([a, b])


def test_absent_slices_count_only_flagged_rows(tmp_path):
    def items(tops):
        return [_item("seen", "tool_gating", 0, tops[0]),
                _item("tool", "tool_gating", 0, tops[1], meta={"unseen_tool": True}),
                _item("domain", "tool_gating", 0, tops[2], meta={"unseen_domain": True}),
                _item("rule", "policy_verdict", 0, tops[3], meta={"unseen_rule": True})]

    base = row_scores([_run(tmp_path, "base.json", items([1, 1, 0, 1]))])
    ft = row_scores([_run(tmp_path, "ft.json", items([1, 0, 0, 0]))])
    out = absent_slices(base, ft)
    assert out["all"] == {"rows": 3, "base": pytest.approx(100 / 3), "ft": 100.0}  # the unflagged row is left out
    assert out["tool_gating"] == {"rows": 2, "base": 50.0, "ft": 100.0}
    assert out["tool_gating/unseen_tool"] == {"rows": 1, "base": 0.0, "ft": 100.0}
    assert out["policy_verdict/unseen_rule"] == {"rows": 1, "base": 0.0, "ft": 100.0}


def _scores(tmp_path, name, right):
    """Four rows per core family in two groups of two; `right[family]` says which of the four the model gets."""
    items = [_item(f"{fam}-{k}", fam, 0, 0 if right[fam][k] else 3) for fam in FAMILIES for k in range(4)]
    return row_scores([_run(tmp_path, name, items)])


def test_gain_interval_resamples_groups_with_both_models_on_one_resample(tmp_path):
    group = {f"{fam}-{k}": f"{fam}-g{k // 2}" for fam in FAMILIES for k in range(4)}
    # the fine-tune is right exactly where the base is, plus one whole group of every family: its gain is the same
    # on every resample that draws that group equally often, and never negative
    base = _scores(tmp_path, "base.json", {fam: [True, True, False, False] for fam in FAMILIES})
    ft = _scores(tmp_path, "ft.json", {fam: [True, True, True, True] for fam in FAMILIES})
    out = gain_interval(base, ft, group, resamples=2000, seed=0)
    assert out["base"] == 50.0 and out["ft"] == 100.0 and out["gain"] == 50.0
    lo, hi = out["gain_95"]
    assert 0.0 <= lo < 50.0 < hi <= 100.0  # group draws vary: the interval has width and brackets the gain
    assert gain_interval(base, ft, group, resamples=2000, seed=0)["gain_95"] == [lo, hi]  # same seed, same interval
    # rows that are their own groups give a narrower interval than the same rows resampled two at a time
    singles = {rid: rid for rid in group}
    s_lo, s_hi = gain_interval(base, ft, singles, resamples=2000, seed=0)["gain_95"]
    assert s_hi - s_lo < hi - lo
    # the same model on both sides: no gain on any resample
    assert gain_interval(base, base, group, resamples=200, seed=0)["gain_95"] == [0.0, 0.0]


def test_gain_interval_needs_every_core_family(tmp_path):
    rows = row_scores([_run(tmp_path, "one.json", [_item("r", "routing", 0, 0)])])
    with pytest.raises(ValueError, match="core family"):
        gain_interval(rows, rows, {"r": "g"})
