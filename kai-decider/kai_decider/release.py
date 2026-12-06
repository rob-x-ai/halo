"""Assembles a print's two Hub releases from the folders downloaded off Modal, and the dataset release, and uploads
them to private repos.

    modal volume get kai-train merged/<run> <root>/<name>                   # the merged print
    for f in <name>-Q8_0.gguf <name>-Q4_K_M.gguf decision.json decision_template.jinja; do  # not the bf16 GGUF
        modal volume get kai-gguf <name>/$f <root>/<name>-GGUF/$f; done
    python -m kai_decider.release --print prints/kai-decider-30b-glimmer.yaml --data ../../data/v1 \
        --config configs/halo/sft-kai-decider-30b-glimmer.yaml --root <root> [--release model|gguf] [--upload]
    python -m kai_decider.release --print prints/kai-decider-30b-glimmer.yaml --data ../../data/v1 \
        --config configs/halo/sft-kai-decider-30b-glimmer.yaml --root <root> --release dataset \
        --export ../../data/export/v1-glimmer --synth ../../data/synth [--upload]

The safetensors release is the merged print with the decision files the GGUF build wrote (decision.json with the fitted
temperatures, decision_template.jinja); the GGUF release is the quantized files. Both carry the base model's notices (its LICENSE and
USAGE_POLICY.md, or the Apache-2.0 text where its hub repo ships none), the Muse Spark Open license, and their card. The dataset release is the build's splits and records,
the print's training export, the teacher-written rows the build read, the Muse Spark Open license and its card.
Uploads go only to private repos.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import yaml
from huggingface_hub import HfApi, hf_hub_download

from .cards import dataset_card, gguf_card, gguf_files, model_card
from .prints import load_print

LICENSES = Path(__file__).resolve().parent.parent / "licenses"
MUSE_LICENSE = "LICENSE-MUSE-SPARK-OPEN.md"
DECISION_FILES = ("decision.json", "decision_template.jinja")
GGUF_QUANTS = ("Q8_0", "Q4_K_M")
# written beside the merged print by the eval runner or the GGUF build, not part of a release
NOT_RELEASED = ("decision_config.json", "systemone.jinja")
SPLITS = ("train", "calib", "test")
DATA_RECORDS = ("lock.json", "stats.json", "shared-sources.json", "qa.json")


def _notices(pc, folder: Path) -> None:
    """The base model's notice files, or, for a base whose hub repo ships no LICENSE (Gemma 4: apache-2.0 on its card),
    the Apache-2.0 text; and the Muse Spark Open license."""
    for f in pc.notices:
        shutil.copyfile(hf_hub_download(pc.hub_id, f, revision=pc.revision), folder / f)
    if "LICENSE" not in pc.notices:
        shutil.copyfile(LICENSES / "apache-2.0.txt", folder / "LICENSE")
    shutil.copyfile(LICENSES / "muse-spark-open-license.txt", folder / MUSE_LICENSE)


def _verify_model(pc, folder: Path) -> None:
    """Raises unless the folder is a whole safetensors release: every shard the index names, config, tokenizer,
    decision files, notices and card."""
    index = json.loads((folder / "model.safetensors.index.json").read_text())
    need = set(index["weight_map"].values()) | {"config.json", "tokenizer.json", "tokenizer_config.json",
                                                *DECISION_FILES, "LICENSE", *pc.notices, MUSE_LICENSE, "README.md"}
    missing = sorted(f for f in need if not (folder / f).is_file())
    if missing:
        raise SystemExit(f"{folder}: missing {missing}")


def _clean(folder: Path, drop: tuple[str, ...]) -> None:
    for f in drop:
        (folder / f).unlink(missing_ok=True)
    for f in folder.glob("._*"):  # AppleDouble files an exFAT volume writes beside each file
        f.unlink()


def assemble_model(print_path: Path, data: Path, config: Path, root: Path) -> Path:
    """<root>/<name>: the merged print, the GGUF build's decision files, the notices and the card."""
    pc = load_print(print_path)
    model, gguf = root / pc.name, root / f"{pc.name}-GGUF"
    for f in DECISION_FILES:  # the GGUF build wrote them with the fitted temperatures; assemble_gguf removes them there
        if (gguf / f).exists():
            shutil.copyfile(gguf / f, model / f)
    _clean(model, NOT_RELEASED)
    _notices(pc, model)
    (model / "README.md").write_text(model_card(data, print_path, config, model))
    _verify_model(pc, model)
    return model


def assemble_gguf(print_path: Path, data: Path, root: Path) -> Path:
    """<root>/<name>-GGUF: exactly the released quantizations, the notices and the card (after assemble_model)."""
    pc = load_print(print_path)
    model, gguf = root / pc.name, root / f"{pc.name}-GGUF"
    quants = sorted(g.stem.rsplit("-", 1)[-1] for g in gguf_files(gguf))
    if quants != sorted(GGUF_QUANTS):
        raise SystemExit(f"{gguf} holds the quantizations {quants}; a release holds exactly {sorted(GGUF_QUANTS)}")
    _clean(gguf, NOT_RELEASED + DECISION_FILES)
    _notices(pc, gguf)
    (gguf / "README.md").write_text(gguf_card(data, print_path, gguf, model))
    return gguf


def assemble_dataset(print_path: Path, data: Path, export: Path, synth: Path, folder: Path) -> Path:
    """`folder`: the splits under data/ (each checked against its lock hash), the build's records, the print's export
    under export/<name>/, the teacher-written rows under sources/synth/, the Muse Spark Open license and the card."""
    pc = load_print(print_path)
    lock = json.loads((data / "lock.json").read_text())
    (folder / "data").mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        src = data / f"{split}.jsonl"
        if hashlib.sha256(src.read_bytes()).hexdigest() != lock["files"][split]["sha256"]:
            raise SystemExit(f"{src} differs from its lock hash: the folder is not the locked build")
        shutil.copyfile(src, folder / "data" / f"{split}.jsonl")
    for f in DATA_RECORDS:
        shutil.copyfile(data / f, folder / f)
    (folder / "export" / pc.name).mkdir(parents=True, exist_ok=True)
    for f in ("train.jsonl", "export.json"):
        shutil.copyfile(export / f, folder / "export" / pc.name / f)
    (folder / "sources" / "synth").mkdir(parents=True, exist_ok=True)
    for f in sorted(q for q in synth.glob("*.jsonl") if not q.name.startswith("._")):
        shutil.copyfile(f, folder / "sources" / "synth" / f.name)
    shutil.copyfile(LICENSES / "muse-spark-open-license.txt", folder / MUSE_LICENSE)
    (folder / "README.md").write_text(dataset_card(data, print_path))
    for d in (folder, *folder.rglob("*")):
        if d.is_dir():
            _clean(d, ())
    return folder


def upload(folder: Path, repo: str, repo_type: str = "model") -> None:
    api = HfApi()
    api.create_repo(repo, repo_type=repo_type, private=True, exist_ok=True)
    if not api.repo_info(repo, repo_type=repo_type).private:
        raise SystemExit(f"{repo} is public: releases go to a private repo until the owner publishes it")
    # one commit; Xet storage dedupes chunks, so a rerun after an interruption sends only what is missing
    api.upload_folder(repo_id=repo, repo_type=repo_type, folder_path=folder, commit_message=f"{folder.name} release",
                      ignore_patterns=["._*", "**/._*", ".DS_Store", "**/.DS_Store", ".cache/**"])


def main() -> None:
    ap = argparse.ArgumentParser(description="assembles a print's safetensors and GGUF releases and uploads them")
    ap.add_argument("--print", dest="print_path", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True, help="the dataset build the print trained on")
    ap.add_argument("--config", type=Path, required=True, help="the Halo training config")
    ap.add_argument("--root", type=Path, required=True, help="holds <name>/ and <name>-GGUF/, downloaded off Modal")
    ap.add_argument("--release", choices=["model", "gguf", "both", "dataset"], default="both",
                    help="which release to assemble (gguf needs the model folder assembled first)")
    ap.add_argument("--export", type=Path, help="the print's export folder (--release dataset)")
    ap.add_argument("--synth", type=Path, help="the teacher-written rows the build read (--release dataset)")
    ap.add_argument("--upload", action="store_true", help="upload what was assembled to its private repo")
    a = ap.parse_args()
    output = yaml.safe_load(a.print_path.read_text())["output"]
    if a.release == "dataset":
        if not (a.export and a.synth):
            ap.error("--release dataset needs --export and --synth")
        folder = assemble_dataset(a.print_path, a.data, a.export, a.synth, a.root / output["hf_dataset"].split("/")[1])
        print(json.dumps({"dataset": sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())}))
        if a.upload:
            upload(folder, output["hf_dataset"], "dataset")
        return
    repo = output["hf_repo"]
    if a.release in ("model", "both"):
        model = assemble_model(a.print_path, a.data, a.config, a.root)
        print(json.dumps({"model": sorted(p.name for p in model.iterdir())}))
        if a.upload:
            upload(model, repo)
    if a.release in ("gguf", "both"):
        gguf = assemble_gguf(a.print_path, a.data, a.root)
        print(json.dumps({"gguf": sorted(p.name for p in gguf.iterdir())}))
        if a.upload:
            upload(gguf, output["hf_gguf_repo"])


if __name__ == "__main__":
    main()
