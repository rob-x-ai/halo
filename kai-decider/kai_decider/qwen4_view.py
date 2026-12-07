"""A view of a Qwen4 checkpoint that Halo's transformers (5.24) loads. transformers 5.26's qwen4_moe classes subclass
qwen4_exp's unchanged, so the view links the weights, renames the config's model types to qwen4_exp and puts the
compat tokenizer at its root. Halo then trains and serves it as its Qwen3.8-Flash-Next family."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

from .prints import load_print

TYPES = {"qwen4_moe": "qwen4_exp", "qwen4_moe_text": "qwen4_exp_text", "qwen4_moe_vision": "qwen4_exp_vision"}
ARCHITECTURES = {"Qwen4MoeForConditionalGeneration": "Qwen4ExpForConditionalGeneration"}
LINKED = ("model.safetensors.index.json", "generation_config.json", "LICENSE")
# a text_only_model run trains Qwen4ExpForCausalLM, whose layers sit at model.layers; the checkpoint (and the class
# Halo's streaming merge plans against) keeps them at model.language_model.layers
TEXT_PREFIX, COMPOSITE_PREFIX = "base_model.model.model.layers.", "base_model.model.model.language_model.layers."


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


def composite_adapter(adapter: Path, out: Path) -> int:
    """A copy of a text-only run's saved adapter under the composite's module names, so Halo's streaming merge
    (scripts/after_training/merge_peft_adapters.py --streaming) folds it into the checkpoint one tensor at a time,
    vision tower and n-gram table passed through. Returns the number of tensors renamed."""
    out.mkdir(parents=True, exist_ok=True)
    for f in adapter.iterdir():
        if f.is_file() and f.name != "adapter_model.safetensors":
            shutil.copyfile(f, out / f.name)
    tensors = load_file(adapter / "adapter_model.safetensors")
    renamed = {COMPOSITE_PREFIX + k.removeprefix(TEXT_PREFIX) if k.startswith(TEXT_PREFIX) else k: v
               for k, v in tensors.items()}
    stray = [k for k in renamed if not k.startswith(COMPOSITE_PREFIX)]
    if stray:
        raise ValueError(f"adapter tensors outside the decoder layers: {stray[:3]}")
    save_file(renamed, out / "adapter_model.safetensors", metadata={"format": "pt"})
    return sum(k.startswith(TEXT_PREFIX) for k in tensors)


def release_dir(merged: Path, snapshot: Path, out: Path) -> None:
    """The merged checkpoint as Qwen4 ships: every file linked, config.json the release's own (qwen4_moe), so
    transformers >= 5.26 and llama.cpp's convert read it as the base model is read."""
    out.mkdir(parents=True, exist_ok=True)
    for f in merged.iterdir():
        if f.is_file() and f.name != "config.json" and not (out / f.name).exists():
            (out / f.name).symlink_to(f.resolve())
    shutil.copyfile(snapshot / "config.json", out / "config.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", dest="print_path", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, help="write a text-only run's adapter under the composite's names to --out")
    ap.add_argument("--merged", type=Path, help="link a merged checkpoint to --out with the release's config")
    a = ap.parse_args()
    pc = load_print(a.print_path)
    if a.adapter:
        print(f"{composite_adapter(a.adapter, a.out)} adapter tensors renamed: {a.out}")
        return
    snapshot = Path(snapshot_download(pc.hub_id, revision=pc.revision))
    if a.merged:
        release_dir(a.merged, snapshot, a.out)
        print(f"{a.merged} with {pc.hub_id}@{pc.revision[:7]}'s config: {a.out}")
        return
    build_view(snapshot, a.out, pc.tokenizer_subfolder)
    print(f"{pc.hub_id}@{pc.revision[:7]} as qwen4_exp: {a.out}")


if __name__ == "__main__":
    main()
