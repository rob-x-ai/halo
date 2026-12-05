"""The statements every card carries (cards/disclosures.yaml), filled from one dataset build.

    python -m kai_decider.cards --data ../../data/v1
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yaml

from .sources import shared_sources_text

DISCLOSURES = Path(__file__).resolve().parent.parent / "cards" / "disclosures.yaml"


def disclosures(data: Path) -> dict[str, str]:
    """{statement: text} with every placeholder filled from the build's lock.json and shared-sources.json; raises
    on a placeholder the build does not provide."""
    lock = json.loads((data / "lock.json").read_text())
    report = json.loads((data / "shared-sources.json").read_text())
    values = {"benchmark_drops": f"{sum(lock['dropped_train_benchmark_overlap']['dropped_by_source'].values()):,}",
              "shared_sources": shared_sources_text(report),
              "matched_share": f"{report['matched_share']:.0%}"}
    return {k: re.sub(r"\{(\w+)\}", lambda m: values[m.group(1)], v)
            for k, v in yaml.safe_load(DISCLOSURES.read_text()).items()}


def main() -> None:
    ap = argparse.ArgumentParser(description="prints the cards' statements filled from a dataset build")
    ap.add_argument("--data", type=Path, required=True)
    print(json.dumps(disclosures(ap.parse_args().data), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
