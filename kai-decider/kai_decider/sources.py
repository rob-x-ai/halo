"""Source-level overlap between the training mix and the public benchmarks, for the cards' {shared_sources}.

Each benchmark's upstream datasets are read from what it declares: the Decision Index kit's pinned sources and the
suite manifest, DecisionPivot's task cards, BEV's dataset card (Typed Decisions, OpenDecisions, JevBench and
DecisionPivot's core track declare none: they are constructed). The training side is every source of the training rows
(a tasksource typed decision by its task's dataset). Names match after normalisation through ALIASES; a pair of names
of which one only contains the other is reported as `near`, for review, and never counted.

    python -m kai_decider.sources --data ../../data/v1 --suite ~/decision-index/suite-0.3 \
        --out ../../data/v1/shared-sources.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
from decision_index.suite.build import acquire
from decision_index.suite.io import Suite
from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download

from .data.common import read_rows
from .eval.systemone import PINS
from .schema import Row

# normalised name -> the dataset it names. A name not listed stands for itself.
ALIASES = {
    "ai2arc": "ARC", "arc": "ARC", "arceasy": "ARC", "arcchallenge": "ARC",
    "banking77": "BANKING77", "bankingdata": "BANKING77",
    "clinc150": "CLINC150", "clinc150oos": "CLINC150", "clincoos": "CLINC150", "ooseval": "CLINC150",
    "schemaguided": "SGD", "sgd": "SGD", "sgdsgdx": "SGD", "dstc8schemaguideddialogue": "SGD",
    "esci": "Amazon ESCI", "escidata": "Amazon ESCI", "amazonesci": "Amazon ESCI",
    "ragtruth": "RAGTruth", "ragtruthresponselevelhallucination": "RAGTruth",
    "hover": "HoVer", "hoverclaimverification": "HoVer",
    "aegisaicontentsafetydataset20": "Aegis 2.0",
    "cuad": "CUAD", "cuadqa": "CUAD", "cuadlicensegrant": "CUAD",
    "maud": "MAUD", "maudtypeofconsideration": "MAUD",
    "nevir": "NevIR",
    "squadv2": "SQuAD 2.0",
    "folio": "FOLIO",
    "civilcomments": "Civil Comments",
    "goemotions": "GoEmotions",
    "massive": "MASSIVE",
    "spartqa": "SpartQA", "spartqamchoice": "SpartQA", "spartqayn": "SpartQA", "spartqabaselines": "SpartQA",
    "helpsteer2": "HelpSteer2",
    "ultrafeedback": "UltraFeedback", "ultrafeedbackpaired": "UltraFeedback", "ultrafeedbackbinarized": "UltraFeedback",
    "smsspam": "SMS Spam Collection", "smsspamcollection": "SMS Spam Collection",
    "ruletaker": "RuleTaker/ProofWriter", "proofwriter": "RuleTaker/ProofWriter",
    "prm800k": "MATH", "prm800kdpo": "MATH", "math": "MATH",
    "amazonpolarity": "Amazon reviews", "amazonmturk": "Amazon reviews",
    "mind2web": "Mind2Web", "multimodalmind2web": "Mind2Web",
    "contractnli": "ContractNLI", "boolq": "BoolQ", "anli": "ANLI", "mmlu": "MMLU", "gsm8k": "GSM8K",
    "hellaswag": "HellaSwag", "winogrande": "WinoGrande",
    "xlamfunctioncalling60k": "xLAM function calling (APIGen)", "apigen": "xLAM function calling (APIGen)",
    "dynabench": "DynaBench", "measuringhatespeech": "Measuring Hate Speech",
    "medqa": "MedQA (USMLE)", "medqausmle4optionshf": "MedQA (USMLE)", "quality": "QuALITY", "winodict": "WinoDict",
}
# URL path parts that name a host, an owner's layout or a file, not a dataset
_GENERIC = {"datasets", "dataset", "tree", "blob", "master", "main", "resolve", "raw", "data", "test", "train", "files",
            "content", "api", "records", "github", "huggingface", "co", "com", "www", "static", "git", "parquet",
            "jsonl", "json", "csv", "zip", "download", "downloads", "refs", "convert", "default"}
MATCHED_SHARE = 0.10  # share of a dataset's checked rows matching one benchmark that marks a common source
_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
_FILE = re.compile(r"\.(json|jsonl|csv|tsv|parquet|zip|gz|git|bag|pkl|db|txt|md)$", re.I)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _canon(name: str) -> str | None:
    n = _norm(name)
    return ALIASES.get(n, n) if len(n) >= 3 else None


def _stem(part: str) -> str:
    return _FILE.sub("", _FILE.sub("", part))  # a file's name without its extensions; "Dataset-2.0" stays whole


def _url_names(url: str) -> list[str]:
    parts = [_stem(p) for p in urlparse(url).path.split("/") if p]
    return [p for p in parts if _norm(p) not in _GENERIC and not re.fullmatch(r"[0-9a-f]{7,40}", p)]


def _hub_subsets(repo: str, revision: str | None) -> set[str]:
    """The top-level folders of a Hub dataset at a revision: a collection's per-source subsets (ToolRet's apigen,
    toolbench, apibank...)."""
    return {f.split("/", 1)[0] for f in list_repo_files(repo, repo_type="dataset", revision=revision) if "/" in f}


def _di_upstream(suite: Path) -> dict[str, set[str]]:
    """Decision Index benchmark -> names of its sources: the kit's pinned fetches per catalog id (with the subsets of
    a pinned Hub dataset), and the manifest's declared sources of the added benchmarks."""
    manifest = Suite(suite).manifest()
    names = {b["catalog_id"]: b["dataset"] for b in manifest["benchmarks"]}
    out: dict[str, set[str]] = {}
    for cid, needs in acquire.NEEDS.items():
        found = {names[cid]}
        for need in needs:
            kind, key = need.split(":", 1)
            url = {"git": lambda k: acquire.GIT[k][0], "gitflat": lambda k: acquire.GIT_FLAT[k][0],
                   "hf": lambda k: "https://huggingface.co/datasets/" + acquire.HF[k][0],
                   "http": lambda k: acquire.HTTP[k][0]}[kind](key)
            found |= {key.rsplit("/", 1)[-1], *_url_names(url)}
            if kind == "hf":
                found |= _hub_subsets(acquire.HF[key][0], acquire.HF[key][1])
        out[f"Decision Index: {names[cid]}"] = found
    for a in manifest["added"]:
        src = a.get("source") or {}
        found = {a["dataset"]}
        if "huggingface" in src:
            found.add(src["huggingface"]["repo"].rsplit("/", 1)[-1])
        if "git" in src:
            found |= set(_url_names(src["git"]["url"]))
        out[f"Decision Index: {a['dataset']}"] = found
    return out


def _decisionpivot_upstream() -> dict[str, set[str]]:
    repo, rev = PINS["decisionpivot"]
    root = Path(snapshot_download(repo, repo_type="dataset", revision=rev, allow_patterns=["tasks/*/task.json"]))
    out = {}
    for t in sorted((root / "tasks").iterdir()):
        card = json.loads((t / "task.json").read_text())
        src = card.get("source") or {}
        found = set(_url_names(src.get("url", "")))
        found |= {_stem(Path(str(f).split(" ")[0]).name) for f in src.get("files", [])}
        found |= {w for w in re.findall(r"[A-Za-z0-9][\w.\-]+", f"{src.get('name', '')} {src.get('split', '')}")
                  if _norm(w) in ALIASES}  # datasets named in the prose only through a listed alias
        out[f"DecisionPivot {card.get('track')}: {card['task']}"] = found
    return out


def _bev_upstream() -> dict[str, set[str]]:
    """The card's sources of the domains of the default test split, the one evaluated (other configs list more)."""
    repo, rev = PINS["bev"]
    card = Path(hf_hub_download(repo, "README.md", repo_type="dataset", revision=rev)).read_text()
    domains = set(pd.read_parquet(hf_hub_download(repo, "data/test.parquet", repo_type="dataset", revision=rev),
                                  columns=["domain"]).domain)
    out = {}
    for line in card.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        links = _LINK.findall(cells[-1]) if len(cells) >= 2 else []
        if links and cells[0] in domains:
            out[f"BEV: {cells[0]}"] = {n for name, url in links for n in (name, *_url_names(url))}
    return out


def benchmark_upstream(suite: Path) -> dict[str, set[str]]:
    return {**_di_upstream(suite), **_decisionpivot_upstream(), **_bev_upstream()}


_BENCH_NAMES = {"typed-decisions": "Typed Decisions", "opendecisions": "OpenDecisions", "jevbench": "JevBench",
                "decisionpivot": "DecisionPivot", "bev": "BEV"}


def _dataset_name(ts_source: str | None, source: str) -> str:
    """A training row's upstream dataset: a tasksource typed decision's task dataset (the first part of its task name,
    the second under multilingual/), any other row's source."""
    if ts_source:
        parts = ts_source.split("/")
        return parts[1] if parts[0] == "multilingual" and len(parts) > 1 else parts[0]
    return source.rsplit("/", 1)[-1]


def _bench_name(label: str) -> str:
    """A benchmark label of the build's overlap records, as the cards name it."""
    if label.startswith("decision-index/"):
        return "Decision Index: " + label.split("/", 1)[1]
    return _BENCH_NAMES.get(label, label)


def training_sources(rows: list[Row]) -> dict[str, int]:
    """Rows per upstream dataset name."""
    out: dict[str, int] = defaultdict(int)
    for r in rows:
        out[_dataset_name(r.meta.get("ts_source"), r.source)] += 1
    return dict(out)


def compare_sources(rows: list[Row], suite: Path, overlap: list[dict] = (), checked: dict[str, int] | None = None) -> dict:
    """{"matched_share", "shared": [{"dataset", "training_rows", "training_names", "benchmarks", "declared_by", "matched",
    "removed_matches"}], "near": [...]}. A training dataset shares its source with a benchmark that declares it, or
    with one that at least MATCHED_SHARE of its checked rows matched (`overlap`: the build's benchmark-overlap.jsonl,
    `checked`: rows per source before the check): a share that large means the two were built from the same data,
    where a few matches are a shared quote or boilerplate. Matched rows were removed either way."""
    train = training_sources(rows)
    bench = benchmark_upstream(suite)
    by_canon: dict[str, dict] = {}
    for name, n in train.items():
        c = _canon(name)
        if c:
            e = by_canon.setdefault(c, {"rows": 0, "names": set()})
            e["rows"] += n
            e["names"].add(name)
    declared: dict[str, set[str]] = defaultdict(set)
    near = set()
    for b, names in bench.items():
        for x in names:
            c = _canon(x)
            if not c:
                continue
            if c in by_canon:
                declared[c].add(b)
                continue
            for t in by_canon:
                lo, hi = sorted((_norm(c), _norm(t)), key=len)
                if len(lo) >= 4 and lo in hi:
                    near.add((t, x, b))

    plain = {r.source for r in rows if not r.meta.get("ts_source")}  # the build keys other rows by tasksource task

    def canon_of(key: str) -> str | None:
        return _canon(_dataset_name(None, key) if key in plain else _dataset_name(key, ""))

    removed: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for x in overlap:
        c = canon_of(x["source"])
        if c in by_canon:
            removed[c][_bench_name(x["benchmark"])] += 1
    before: dict[str, int] = defaultdict(int)
    for key, n in (checked or {}).items():
        if c := canon_of(key):
            before[c] += n
    matched = {c: {b for b, n in bs.items() if before.get(c) and n / before[c] >= MATCHED_SHARE} for c, bs in removed.items()}
    out = []
    for c in sorted(by_canon):
        dec = declared.get(c, set())
        # a matched benchmark already named by one of its declaring sections ("BEV: Spam detection") adds nothing
        bs = dec | {b for b in matched.get(c, set()) if not any(d == b or d.startswith(f"{b}:") for d in dec)}
        if bs:
            out.append({"dataset": c, "training_rows": by_canon[c]["rows"], "training_names": sorted(by_canon[c]["names"]),
                        "benchmarks": sorted(bs), "declared_by": sorted(declared.get(c, set())),
                        "matched": {b: round(removed[c][b] / before[c], 3) for b in sorted(matched.get(c, set()))},
                        "removed_matches": dict(sorted(removed.get(c, {}).items()))})
    return {"matched_share": MATCHED_SHARE, "shared": out,
            "near": [{"training": t, "benchmark_source": x, "benchmark": b} for t, x, b in sorted(near)]}


def shared_sources_text(report: dict) -> str:
    """The cards' {shared_sources}: each shared dataset with the benchmarks that declare it."""
    return "; ".join(f"{s['dataset']} ({', '.join(s['benchmarks'])})" for s in report["shared"])


def main() -> None:
    ap = argparse.ArgumentParser(description="source-level overlap of a dataset build's training split")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--suite", type=Path, required=True, help="the imported Decision Index suite folder (suite-0.3)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    overlap = [json.loads(x) for x in (a.data / "benchmark-overlap.jsonl").read_text().splitlines() if x.strip()]
    checked = json.loads((a.data / "lock.json").read_text())["dropped_train_benchmark_overlap"]["checked_by_source"]
    report = compare_sources(read_rows(a.data / "train.jsonl"), a.suite, overlap, checked)
    a.out.write_text(json.dumps(report, indent=1))
    for s in report["shared"]:
        print(f"{s['dataset']:<28} {s['training_rows']:>6}  declared by {s['declared_by']}  matched {s['matched']}")
    print(f"near (review): {len(report['near'])}")
    for n in report["near"]:
        print("  ", n)


if __name__ == "__main__":
    main()
