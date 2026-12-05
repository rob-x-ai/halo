"""The Decision Index suite (apolinario/decision-index), as the kit rebuilds it on this machine.

The suite is not redistributed: `decision-index suite rebuild --work <work>` builds it from pinned sources. This
module reads the rebuilt requests: every normalised item (not only the frozen selection) for decontamination, and
a uniform sample of them for latency.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
from collections.abc import Iterator
from pathlib import Path

KIT_REPO, KIT_COMMIT = "apolinario/decision-index", "25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d"


def _lines(path: Path) -> Iterator[str]:
    with (gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8")) as f:
        yield from f


def suite_requests(work: Path) -> dict[str, list[dict]]:
    """{benchmark: [{"state", "questions"}]} from every rebuilt rows file under the kit's work folder."""
    root = Path(work) / "artifacts" / "benchmark-suite"
    files = sorted(p for p in root.rglob("*.jsonl*") if p.suffix in (".jsonl", ".gz") and "raw" not in p.relative_to(root).parts
                   and not p.name.startswith("._"))
    if not files:
        raise FileNotFoundError(f"no rebuilt Decision Index rows under {root}: run `decision-index suite rebuild --work {work}`")
    out: dict[str, dict[str, dict]] = {}
    for p in files:
        for line in _lines(p):
            row = json.loads(line)
            if not isinstance(row, dict) or "questions" not in row or "state" not in row:
                continue
            bench = row.get("benchmark") or row.get("family") or p.stem.split(".")[0]
            key = json.dumps([row["state"], row["questions"]], sort_keys=True, ensure_ascii=False)
            out.setdefault(bench, {})[key] = {"state": row["state"], "questions": row["questions"]}
    return {b: list(v.values()) for b, v in sorted(out.items())}


def latency_sample(work: Path, n: int, seed: int = 0) -> list[dict]:
    """`n` requests drawn uniformly over every rebuilt request, each tagged with its benchmark."""
    pool = [{"benchmark": b, **r} for b, reqs in suite_requests(work).items() for r in reqs]
    return random.Random(seed).sample(pool, min(n, len(pool)))


def main() -> None:
    ap = argparse.ArgumentParser(description="writes a latency sample of the rebuilt Decision Index requests")
    ap.add_argument("--work", type=Path, required=True, help="the kit's work folder")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    reqs = latency_sample(a.work, a.n)
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in reqs))
    print(json.dumps({"requests": len(reqs), "questions_mean": sum(len(r["questions"]) for r in reqs) / len(reqs)}))


if __name__ == "__main__":
    main()
