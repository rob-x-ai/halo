"""The cards' statements are filled from the build's own files: every placeholder, no hand-typed number."""

from __future__ import annotations

import json

from kai_decider.cards import disclosures, gguf_files

LOCK = {"dropped_train_benchmark_overlap": {"dropped_by_source": {"a": 1200, "b": 34}}}
REPORT = {"matched_share": 0.1, "near": [],
          "shared": [{"dataset": "BANKING77", "benchmarks": ["BANKING77"]},
                     {"dataset": "xLAM function calling (APIGen)", "benchmarks": ["BFCL", "ToolRet"]}]}


def test_disclosures_fill_every_placeholder_from_the_build(tmp_path):
    (tmp_path / "lock.json").write_text(json.dumps(LOCK))
    (tmp_path / "shared-sources.json").write_text(json.dumps(REPORT))
    text = disclosures(tmp_path)["benchmark_exposure"]
    assert "1,234 rows" in text
    assert "at least 10% of its checked" in text
    assert "BANKING77 (BANKING77); xLAM function calling (APIGen) (BFCL, ToolRet)" in text
    assert "{" not in text and "}" not in text


def test_gguf_files_skip_the_appledouble_files_of_an_exfat_volume(tmp_path):
    (tmp_path / "m-Q8_0.gguf").write_bytes(b"0" * 20)
    (tmp_path / "m-Q4_K_M.gguf").write_bytes(b"0" * 10)
    (tmp_path / "._m-Q8_0.gguf").write_bytes(b"0" * 4096)
    assert [p.name for p in gguf_files(tmp_path)] == ["m-Q8_0.gguf", "m-Q4_K_M.gguf"]
