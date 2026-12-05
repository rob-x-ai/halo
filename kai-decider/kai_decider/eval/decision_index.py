"""The Decision Index public suite (apolinario/decision-index), as the kit rebuilds and imports it on this machine.

The suite is not redistributed: `decision-index suite rebuild` builds it from pinned sources and `suite import`
stages it, hash-checked, in a suite folder (suite-0.3/). This module reads that folder: every request, for
decontamination, and a uniform sample of them for latency.

    python -m kai_decider.eval.decision_index --suite ~/decision-index/suite-0.3 --n 1500 --out latency-sample.jsonl
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
from pathlib import Path

KIT_REPO, KIT_COMMIT = "apolinario/decision-index", "25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d"
ROWS_FILES = ("selected-rows.jsonl.gz", "added-rows.jsonl.gz", "gsm8k-rows.jsonl.gz")  # suite 0.3


def suite_requests(suite: Path) -> dict[str, list[dict]]:
    """{benchmark: [{"state", "questions"}]} of every request of the imported suite."""
    missing = [f for f in ROWS_FILES if not (Path(suite) / f).exists()]
    if missing:
        raise FileNotFoundError(f"{suite} lacks {missing}: run `decision-index suite rebuild` and `suite import`")
    out: dict[str, list[dict]] = {}
    for f in ROWS_FILES:
        with gzip.open(Path(suite) / f, "rt", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                out.setdefault(row["_evaluation"]["dataset"], []).append({"state": row["state"], "questions": row["questions"]})
    return dict(sorted(out.items()))


def latency_sample(suite: Path, n: int, seed: int = 0) -> list[dict]:
    """`n` requests drawn uniformly over every request of the suite, each tagged with its benchmark."""
    pool = [{"benchmark": b, **r} for b, reqs in suite_requests(suite).items() for r in reqs]
    return random.Random(seed).sample(pool, min(n, len(pool)))


def main() -> None:
    ap = argparse.ArgumentParser(description="writes a latency sample of the Decision Index public suite")
    ap.add_argument("--suite", type=Path, required=True, help="the imported suite folder (suite-0.3)")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    reqs = latency_sample(a.suite, a.n)
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in reqs))
    print(json.dumps({"requests": len(reqs), "questions_mean": sum(len(r["questions"]) for r in reqs) / len(reqs)}))


if __name__ == "__main__":
    main()
