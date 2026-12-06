"""The Decision Index public suite (apolinario/decision-index), as the kit rebuilds and imports it on this machine.

The suite is not redistributed: `decision-index suite rebuild` builds it from pinned sources and `suite import`
stages it in a suite folder (suite-0.3/). This module reads that folder through the kit's own Suite, hash-checked:
every request in its files for decontamination, and a uniform sample of the requests the edition scores for latency.

    python -m kai_decider.eval.decision_index --suite ~/decision-index/suite-0.3 --n 1500 --out latency-sample.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from decision_index.runner import iter_rows
from decision_index.suite.io import Suite

from ..schema import DRAW


def _suite(path: Path) -> Suite:
    suite = Suite(path)
    suite.verify()  # raises unless every rows file matches the edition's frozen hashes
    return suite


def suite_requests(path: Path) -> dict[str, list[dict]]:
    """{benchmark: [{"state", "questions"}]} of every request in the suite's files, retired and excluded rows
    included: training stays clear of all of them."""
    out: dict[str, list[dict]] = {}
    for row in iter_rows(_suite(path).row_paths):
        out.setdefault(row["_evaluation"]["dataset"], []).append({"state": row["state"], "questions": row["questions"]})
    return dict(sorted(out.items()))


def latency_sample(path: Path, n: int) -> list[dict]:
    """`n` requests drawn uniformly over the requests the edition scores, each tagged with its benchmark."""
    pool = [{"benchmark": r["_evaluation"]["dataset"], "run_id": r["_evaluation"]["run_id"], "state": r["state"],
             "questions": r["questions"]} for r in _suite(path).rows(apply_exclusions=True)]
    return random.Random(DRAW).sample(pool, min(n, len(pool)))


def main() -> None:
    ap = argparse.ArgumentParser(description="writes a latency sample of the Decision Index public suite")
    ap.add_argument("--suite", type=Path, required=True, help="the imported suite folder (suite-0.3)")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    reqs = latency_sample(a.suite, a.n)
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in reqs))
    print(json.dumps({"requests": len(reqs), "benchmarks": len({r["benchmark"] for r in reqs}),
                      "questions_mean": sum(len(r["questions"]) for r in reqs) / len(reqs)}))


if __name__ == "__main__":
    main()
