"""Assembles a print's two Hub releases from the folders downloaded off Modal, and uploads them to private repos.

    modal volume get kai-train merged/<run> <root>/<name>                   # the merged print
    for f in <name>-Q8_0.gguf <name>-Q4_K_M.gguf decision.json decision_template.jinja; do  # not the bf16 GGUF
        modal volume get kai-gguf <name>/$f <root>/<name>-GGUF/$f; done
    python -m kai_decider.release --print prints/kai-decider-30b-glimmer.yaml --data ../../data/v1 \
        --config configs/halo/sft-kai-decider-30b-glimmer.yaml --seed 0 --root <root> [--upload]

The safetensors release is the merged print with the decision files the GGUF build wrote (decision.json with the fitted
temperatures, decision_template.jinja); the GGUF release is the quantized files. Both carry the base model's LICENSE and
USAGE_POLICY.md, the Muse Spark Open license, and their card. Uploads go only to private repos.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml
from huggingface_hub import HfApi, hf_hub_download

from .cards import gguf_card, model_card
from .prints import load_print

LICENSES = Path(__file__).resolve().parent.parent / "licenses"
MUSE_LICENSE = "LICENSE-MUSE-SPARK-OPEN.md"
BASE_NOTICES = ("LICENSE", "USAGE_POLICY.md")
DECISION_FILES = ("decision.json", "decision_template.jinja")
GGUF_QUANTS = ("Q8_0", "Q4_K_M")
# written beside the merged print by the eval runner or the GGUF build, not part of a release
NOT_RELEASED = ("decision_config.json", "systemone.jinja")


def _notices(pc, folder: Path) -> None:
    for f in BASE_NOTICES:
        shutil.copyfile(hf_hub_download(pc.hub_id, f, revision=pc.revision), folder / f)
    shutil.copyfile(LICENSES / "muse-spark-open-license.txt", folder / MUSE_LICENSE)


def _verify_model(folder: Path) -> None:
    """Raises unless the folder is a whole safetensors release: every shard the index names, config, tokenizer,
    decision files, notices and card."""
    index = json.loads((folder / "model.safetensors.index.json").read_text())
    need = set(index["weight_map"].values()) | {"config.json", "tokenizer.json", "tokenizer_config.json",
                                                *DECISION_FILES, *BASE_NOTICES, MUSE_LICENSE, "README.md"}
    missing = sorted(f for f in need if not (folder / f).is_file())
    if missing:
        raise SystemExit(f"{folder}: missing {missing}")


def assemble(print_path: Path, data: Path, config: Path, seed: int, root: Path) -> tuple[Path, Path]:
    pc = load_print(print_path)
    model, gguf = root / pc.name, root / f"{pc.name}-GGUF"
    for f in DECISION_FILES:
        shutil.copyfile(gguf / f, model / f)
    for folder in (model, gguf):
        for f in NOT_RELEASED + (DECISION_FILES if folder == gguf else ()):
            (folder / f).unlink(missing_ok=True)
        for f in folder.glob("._*"):
            f.unlink()
        _notices(pc, folder)
    quants = sorted(g.stem.rsplit("-", 1)[-1] for g in gguf.glob("*.gguf"))
    if quants != sorted(GGUF_QUANTS):
        raise SystemExit(f"{gguf} holds the quantizations {quants}; a release holds exactly {sorted(GGUF_QUANTS)}")
    (model / "README.md").write_text(model_card(data, print_path, config, seed, model))
    (gguf / "README.md").write_text(gguf_card(data, print_path, gguf, model))
    _verify_model(model)
    return model, gguf


def upload(folder: Path, repo: str) -> None:
    api = HfApi()
    if not api.model_info(repo).private:
        raise SystemExit(f"{repo} is public: releases go to a private repo until the owner publishes it")
    api.upload_large_folder(repo_id=repo, repo_type="model", folder_path=folder, private=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="assembles a print's safetensors and GGUF releases and uploads them")
    ap.add_argument("--print", dest="print_path", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True, help="the dataset build the print trained on")
    ap.add_argument("--config", type=Path, required=True, help="the Halo training config")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--root", type=Path, required=True, help="holds <name>/ and <name>-GGUF/, downloaded off Modal")
    ap.add_argument("--upload", action="store_true", help="upload both folders to their private repos")
    a = ap.parse_args()
    model, gguf = assemble(a.print_path, a.data, a.config, a.seed, a.root)
    repo = yaml.safe_load(a.print_path.read_text())["output"]["hf_repo"]
    print(json.dumps({"model": sorted(p.name for p in model.iterdir()), "gguf": sorted(p.name for p in gguf.iterdir())},
                     indent=1))
    if a.upload:
        upload(model, repo)
        upload(gguf, f"{repo}-GGUF")


if __name__ == "__main__":
    main()
