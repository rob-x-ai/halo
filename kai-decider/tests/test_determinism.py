"""A builder's rows must not depend on Python's string-hash seed: the same input gives byte-identical rows under any
PYTHONHASHSEED, so a set iterated in hash order fails here instead of in a second full build."""

from __future__ import annotations

import os
import subprocess
import sys

AEGIS = """
import json
from kai_decider.data.policy import aegis

rows = []
for i in range(40):
    cats = ["Violence", "Sexual", "Profanity", "Hate/Identity Hate", "Immoral/Unethical"][i % 5]
    if i % 3 == 0:
        rows.append({"id": f"p{i}", "prompt": f"prompt {i}", "prompt_label": "safe", "response": None,
                     "response_label": None, "violated_categories": ""})
    elif i % 3 == 1:
        rows.append({"id": f"p{i}", "prompt": f"prompt {i}", "prompt_label": "unsafe", "response": None,
                     "response_label": None, "violated_categories": cats + ", Profanity"})
    else:
        rows.append({"id": f"p{i}", "prompt": f"prompt {i}", "prompt_label": "unsafe", "response": f"reply {i}",
                     "response_label": "safe" if i % 2 else "unsafe", "violated_categories": cats})
for split in ("train", "test"):
    for r in aegis(rows, split, seed=0):
        print(json.dumps(r.to_json(), sort_keys=True))
"""


def _run(code: str, hash_seed: int) -> str:
    env = {**os.environ, "PYTHONHASHSEED": str(hash_seed)}
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout


def test_aegis_rows_do_not_depend_on_hash_seed():
    first = _run(AEGIS, 1)
    assert len(first.splitlines()) >= 40  # every item yields rows: the comparison below is not of two empty outputs
    for hash_seed in (2, 3, 4):
        assert _run(AEGIS, hash_seed) == first, f"aegis rows differ between PYTHONHASHSEED=1 and {hash_seed}"
