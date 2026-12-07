"""A view of a Qwen4 checkpoint that Halo's transformers (5.24) loads. transformers 5.26's qwen4_moe classes subclass
qwen4_exp's unchanged, so the view links the weights, renames the config's model types to qwen4_exp and puts the
compat tokenizer at its root. Halo then trains and serves it as its Qwen3.8-Flash-Next family."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

from .prints import load_print

TYPES = {"qwen4_moe": "qwen4_exp", "qwen4_moe_text": "qwen4_exp_text", "qwen4_moe_vision": "qwen4_exp_vision"}
ARCHITECTURES = {"Qwen4MoeForConditionalGeneration": "Qwen4ExpForConditionalGeneration"}
LINKED = ("model.safetensors.index.json", "generation_config.json", "LICENSE")


def as_exp_config(config: dict) -> dict:
    """The release config under qwen4_exp's names; the MTP fields 5.26 added are dropped (5.24 reads mtp_num_hidden_layers)."""
    c = json.loads(json.dumps(config))
    c["model_type"] = TYPES[c["model_type"]]
    c["architectures"] = [ARCHITECTURES[a] for a in c["architectures"]]
    for sub in ("text_config", "vision_config"):
        c[sub]["model_type"] = TYPES[c[sub]["model_type"]]
    for k in ("num_mtp_layers", "mtp_layer_types"):
        c["text_config"].pop(k, None)
    return c


def build_view(snapshot: Path, out: Path, tokenizer_subfolder: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for f in snapshot.iterdir():
        if f.suffix == ".safetensors" or f.name in LINKED:
            link = out / f.name
            if not link.exists():
                link.symlink_to(f.resolve())
    for f in (snapshot / tokenizer_subfolder).iterdir():
        shutil.copyfile(f, out / f.name)
    (out / "config.json").write_text(json.dumps(as_exp_config(json.loads((snapshot / "config.json").read_text())),
                                                indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", dest="print_path", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    pc = load_print(a.print_path)
    snapshot = Path(snapshot_download(pc.hub_id, revision=pc.revision))
    build_view(snapshot, a.out, pc.tokenizer_subfolder)
    print(f"{pc.hub_id}@{pc.revision[:7]} as qwen4_exp: {a.out}")


if __name__ == "__main__":
    main()
