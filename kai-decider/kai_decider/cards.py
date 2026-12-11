"""The cards of a print's Hub repos (safetensors, GGUF, MLX, NVFP4) and of the dataset repo, rendered from one dataset build,
the print, its training config and the files the repo ships; the statements every card includes come from
cards/disclosures.yaml.

    python -m kai_decider.cards --data ../../data/v1 --print prints/kai-decider-30b-glimmer.yaml \
        --config configs/halo/sft-kai-decider-30b-glimmer.yaml --model-dir <release> --gguf-dir <gguf release> \
        [--dataset-dir <dataset release>] [--mlx-dir <MLX conversion> ...] [--nvfp4-dir <NVFP4 export>]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import jinja2
import yaml

from .data.common import read_rows
from .data.teacher import DEFAULT_MODEL as TEACHER_MODEL
from .prints import load_print
from .sources import shared_sources_text

CARDS = Path(__file__).resolve().parent.parent / "cards"
DISCLOSURES = CARDS / "disclosures.yaml"
FAMILIES = CARDS / "families.yaml"
PRINTS = CARDS.parent / "prints"
MLX_DECIDE = Path(__file__).resolve().parent / "mlx_decide.py"
TEACHER_SOURCE = "synthetic/muse-spark-open"
OLLAMA, LLAMA_CPP = "v0.40.21", "b12973"  # the runtime builds the GGUFs are checked on
VLLM, SGLANG = "0.35.0", "1.0.0"  # the server images the NVFP4 exports are checked on
NVFP4_CALIB_ROWS = 512  # training prompts the NVFP4 export is calibrated on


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


def _families(data: Path) -> tuple[int, list[dict]]:
    """(training rows, one table row per family with its task and its sources by rows)."""
    tasks = yaml.safe_load(FAMILIES.read_text())
    rows = read_rows(data / "train.jsonl")
    by_family: dict[str, Counter] = defaultdict(Counter)
    tasksets: dict[str, set] = defaultdict(set)
    for r in rows:
        by_family[r.family][r.source] += 1
        if r.meta.get("ts_source"):
            tasksets[r.source].add(r.meta["ts_source"])
    missing = sorted(set(by_family) - set(tasks))
    if missing:
        raise SystemExit(f"cards/families.yaml describes no task for families {missing}: add a line for each")

    def name(src: str) -> str:
        if src == TEACHER_SOURCE:
            return "teacher-written, labelled by construction"
        return f"{src}, {len(tasksets[src])} datasets" if tasksets.get(src) else src

    table = [{"name": f, "task": tasks[f], "rows": sum(c.values()),
              "sources": "; ".join(f"{name(s)} ({n:,})" for s, n in c.most_common())} for f, c in by_family.items()]
    return len(rows), sorted(table, key=lambda t: -t["rows"])


def _licenses(data: Path) -> list[dict]:
    """One table row per source over all splits: its rows and its license, or, where the rows carry several (the
    tasksource recasts keep each upstream dataset's), how many and the most common."""
    by_source: dict[str, Counter] = defaultdict(Counter)
    for split in ("train", "calib", "test"):
        for r in read_rows(data / f"{split}.jsonl"):
            by_source[r.source][r.license] += 1

    def text(c: Counter) -> str:
        if len(c) == 1:
            return next(iter(c))
        top = ", ".join(f"`{lic}`" for lic, _ in c.most_common(3))
        return f"per row, from the upstream dataset ({len(c)} licenses; most rows {top})"

    return sorted(({"source": s, "rows": sum(c.values()), "license": text(c)} for s, c in by_source.items()),
                  key=lambda t: -t["rows"])


def gguf_files(folder: Path) -> list[Path]:
    """The folder's GGUF files, largest first, without the `._*` AppleDouble files an exFAT volume writes beside them."""
    return sorted((p for p in folder.glob("*.gguf") if not p.name.startswith("._")), key=lambda p: -p.stat().st_size)


SPLIT = re.compile(r"(.+)-(\d{5})-of-(\d{5})")  # llama-gguf-split's part names


def gguf_rows(folder: Path) -> list[dict]:
    """One row per quantization, largest first: a file over the Hub's 50 GB limit is uploaded in parts
    (llama-gguf-split, `<name>-00001-of-00002.gguf`), which make one row with their total size."""
    rows: dict[str, dict] = {}
    for p in gguf_files(folder):
        m = SPLIT.fullmatch(p.stem)
        stem = m.group(1) if m else p.stem
        r = rows.setdefault(stem, {"names": [], "quant": stem.rsplit("-", 1)[-1], "bytes": 0})
        r["names"].append(p.name)
        r["bytes"] += p.stat().st_size
    return [{"name": "`, `".join(sorted(r["names"])), "first": sorted(r["names"])[0], "quant": r["quant"],
             "parts": len(r["names"]), "size": f"{r['bytes'] / 1e9:.1f} GB"}
            for r in sorted(rows.values(), key=lambda r: -r["bytes"])]


def _temperatures(release: Path) -> str:
    temps = json.loads((release / "decision.json").read_text()).get("temperature") or {}
    return ", ".join(f"`{t}` {v:.3g}" for t, v in sorted(temps.items()))


def _render(template: str, **values) -> str:
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(CARDS), undefined=jinja2.StrictUndefined,
                             keep_trailing_newline=True)
    return env.get_template(template).render(**values)


def model_card(data: Path, print_path: Path, config: Path, release: Path) -> str:
    pc = load_print(print_path)
    train_rows, families = _families(data)
    split = json.loads((data / "lock.json").read_text())["files"]
    raw = yaml.safe_load(Path(print_path).read_text())
    results = CARDS / "results" / f"{pc.name}.json"  # written from the print's saved eval results, when it has them
    return _render("model-card.jinja", d=disclosures(data), name=pc.name, repo=raw["output"]["hf_repo"],
                   results=json.loads(results.read_text()) if results.exists() else None,
                   dataset=raw["output"]["hf_dataset"], gguf_repo=raw["output"]["hf_gguf_repo"],
                   base=pc.hub_id, revision=pc.revision, temperatures=_temperatures(release), train_rows=train_rows,
                   families=families, test_rows=split["test"]["rows"], calib_rows=split["calib"]["rows"],
                   cfg=yaml.safe_load(config.read_text()), gpus=raw["halo"]["gpus"],
                   gpu_type=raw["halo"]["gpu_type"], load_model_first=pc.load_model_first, auto_class=pc.auto_class,
                   usage_policy="USAGE_POLICY.md" in pc.notices, mlx_repo=raw["output"]["mlx"]["repo"],
                   nvfp4_repo=raw["output"].get("nvfp4", {}).get("repo"), serving_note=raw["output"].get("serving_note"),
                   vllm=VLLM, sglang=SGLANG)


def dataset_card(data: Path, print_path: Path) -> str:
    """The dataset repo's card: splits, families, sources and their licenses, how it was built, the disclosures."""
    pc = load_print(print_path)
    train_rows, families = _families(data)
    split = json.loads((data / "lock.json").read_text())["files"]
    # every print has its export here; the released ones (with saved results) are linked; the print named first
    others = [load_print(p) for p in sorted(PRINTS.glob("*.yaml")) if not p.name.startswith("._")]
    exports = [pc] + [o for o in others if o.name != pc.name]
    released = [pc] + [o for o in others if o.name != pc.name and (CARDS / "results" / f"{o.name}.json").exists()]
    return _render("dataset-card.jinja", d=disclosures(data), train_rows=train_rows, calib_rows=split["calib"]["rows"],
                   test_rows=split["test"]["rows"], families=families, licenses=_licenses(data), teacher=TEACHER_MODEL,
                   prints=[{"name": r.name, "repo": r.output["hf_repo"]} for r in released],
                   exports=[{"name": e.name} for e in exports])


def gguf_card(data: Path, print_path: Path, release: Path, model_release: Path) -> str:
    """The GGUF repo's card; the temperatures its files carry are those of the safetensors release's decision.json."""
    pc = load_print(print_path)
    raw = yaml.safe_load(Path(print_path).read_text())
    files = gguf_rows(release)
    if not files:
        raise SystemExit(f"no GGUF in {release}")
    results = CARDS / "results" / f"{pc.name}.json"
    parity = json.loads(results.read_text()).get("gguf_parity") if results.exists() else None
    return _render("gguf-card.jinja", d=disclosures(data), name=pc.name, repo=raw["output"]["hf_repo"],
                   gguf_repo=raw["output"]["hf_gguf_repo"],
                   base=pc.hub_id, temperatures=_temperatures(model_release), files=files, ollama=OLLAMA,
                   llama_cpp=LLAMA_CPP, usage_policy="USAGE_POLICY.md" in pc.notices, parity=parity,
                   split=next((f for f in files if f["parts"] > 1), None))


def mlx_card(data: Path, print_path: Path, release: Path, model_release: Path) -> str:
    """The card of one of a print's MLX conversions (output.mlx in the print); its code is kai_decider/mlx_decide.py."""
    pc = load_print(print_path)
    raw = yaml.safe_load(Path(print_path).read_text())
    mlx = raw["output"]["mlx"]
    quant = json.loads((release / "config.json").read_text())["quantization"]
    bits, other_bits = quant["bits"], {4: 8, 8: 4}[quant["bits"]]
    size = sum(p.stat().st_size for p in release.glob("*.safetensors") if not p.name.startswith("._"))
    results = CARDS / "results" / f"{pc.name}.json"
    checks = json.loads(results.read_text()).get("mlx_checks", {}) if results.exists() else {}
    code = MLX_DECIDE.read_text().split('"""', 2)[2].strip()  # the module without its docstring
    return _render("mlx-card.jinja", d=disclosures(data), name=pc.name, repo=raw["output"]["hf_repo"],
                   gguf_repo=raw["output"]["hf_gguf_repo"], mlx_repo=mlx["repo"].format(bits=bits),
                   other_repo=mlx["repo"].format(bits=other_bits), other_bits=other_bits, bits=bits,
                   group_size=quant["group_size"], size=f"{size / 1e9:.1f} GB", mlx=mlx, check=checks.get(str(bits)),
                   code=code, base=pc.hub_id, temperatures=_temperatures(model_release),
                   usage_policy="USAGE_POLICY.md" in pc.notices)


def nvfp4_card(data: Path, print_path: Path, release: Path) -> str:
    """The card of a print's NVFP4 export (output.nvfp4 in the print), served by vLLM and SGLang on /v1/systemone."""
    pc = load_print(print_path)
    raw = yaml.safe_load(Path(print_path).read_text())
    hq = json.loads((release / "hf_quant_config.json").read_text())
    size = sum(p.stat().st_size for p in release.glob("*.safetensors") if not p.name.startswith("._"))
    results = CARDS / "results" / f"{pc.name}.json"
    check = json.loads(results.read_text()).get("nvfp4_check") if results.exists() else None
    return _render("nvfp4-card.jinja", d=disclosures(data), name=pc.name, repo=raw["output"]["hf_repo"],
                   gguf_repo=raw["output"]["hf_gguf_repo"], nvfp4_repo=raw["output"]["nvfp4"]["repo"],
                   dataset=raw["output"]["hf_dataset"], size=f"{size / 1e9:.1f} GB", check=check,
                   modelopt=hq["producer"]["version"], group_size=hq["quantization"]["group_size"],
                   calib_rows=NVFP4_CALIB_ROWS, vllm=VLLM, sglang=SGLANG, base=pc.hub_id,
                   usage_policy="USAGE_POLICY.md" in pc.notices)


def main() -> None:
    ap = argparse.ArgumentParser(description="writes README.md of a print's safetensors, GGUF, MLX and NVFP4 release folders")
    ap.add_argument("--data", type=Path, required=True, help="the dataset build the print trained on")
    ap.add_argument("--print", dest="print_path", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True, help="the Halo training config")
    ap.add_argument("--model-dir", type=Path, help="the safetensors release folder (with decision.json)")
    ap.add_argument("--gguf-dir", type=Path, help="the GGUF release folder (needs --model-dir for the temperatures)")
    ap.add_argument("--dataset-dir", type=Path, help="the dataset release folder")
    ap.add_argument("--mlx-dir", type=Path, action="append", default=[],
                    help="an MLX conversion folder (repeatable; needs --model-dir for the temperatures)")
    ap.add_argument("--nvfp4-dir", type=Path, help="the NVFP4 export folder")
    a = ap.parse_args()
    if (a.gguf_dir or a.mlx_dir) and not a.model_dir:
        ap.error("--gguf-dir and --mlx-dir need --model-dir: they carry the safetensors release's temperatures")
    if a.model_dir:
        (a.model_dir / "README.md").write_text(model_card(a.data, a.print_path, a.config, a.model_dir))
    if a.gguf_dir:
        (a.gguf_dir / "README.md").write_text(gguf_card(a.data, a.print_path, a.gguf_dir, a.model_dir))
    if a.dataset_dir:
        (a.dataset_dir / "README.md").write_text(dataset_card(a.data, a.print_path))
    for folder in a.mlx_dir:
        (folder / "README.md").write_text(mlx_card(a.data, a.print_path, folder, a.model_dir))
    if a.nvfp4_dir:
        (a.nvfp4_dir / "README.md").write_text(nvfp4_card(a.data, a.print_path, a.nvfp4_dir))
    if not (a.model_dir or a.gguf_dir or a.dataset_dir or a.mlx_dir or a.nvfp4_dir):
        print(json.dumps(disclosures(a.data), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
