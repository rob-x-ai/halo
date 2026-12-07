"""Per-base-model ("print") configuration. Adding a base model is a new YAML file under prints/, not new code."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REQUIRED = ("name", "track", "base", "chat", "halo", "output")


@dataclass
class Print:
    name: str
    track: str
    hub_id: str
    revision: str | None
    auto_class: str
    dtype: str
    attn_implementation: str | None  # from_pretrained's, when the print names one (else transformers' default)
    eval_template_kwargs: dict[str, Any]
    answer_prefill: str
    turn_end: str  # the token that closes a model turn: generation stops there
    halo: dict[str, Any]
    output: dict[str, Any]
    raw: dict[str, Any] = field(repr=False, default_factory=dict)
    # pipeline("decision") must be handed the model loaded with auto_class (transformers maps the model type to a
    # decision head the checkpoint does not ship)
    load_model_first: bool = False
    # the base model's notice files its releases copy from the hub repo
    notices: tuple[str, ...] = ("LICENSE", "USAGE_POLICY.md")
    # where the hub repo keeps a tokenizer transformers loads without remote code (Qwen4: tokenizer-compat)
    tokenizer_subfolder: str | None = None
    # load through Halo's family patches and finalization, as its trainer does (Qwen4's n-gram table stays in host
    # memory, its sparse attention runs on Halo's kernels); needs Halo on the path
    halo_load: bool = False
    # where pipeline("decision") places the model: "auto" leaves Qwen4's n-gram table in host memory, as transformers
    # (>= 5.26, _no_placement_params) does where it does not fit beside the weights
    pipeline_device_map: str = "cuda"
    # prompt tokens (padding included) in one forward pass of the logit evals: lower it where the weights leave a
    # 96 GB GPU little room (Qwen3.8-27B ran out of memory on BEV's longest prompts at the default)
    eval_tokens_per_batch: int = 24576

    def load_tokenizer(self, model_id: str | None = None, revision: str | None = None):
        """The base model's tokenizer, or a model directory's own (a merged print keeps it at its root)."""
        from transformers import AutoTokenizer

        if model_id is None or model_id == self.hub_id:
            return AutoTokenizer.from_pretrained(self.hub_id, revision=revision or self.revision,
                                                 subfolder=self.tokenizer_subfolder or "")
        return AutoTokenizer.from_pretrained(model_id, revision=revision)

    def load_kwargs(self) -> dict[str, Any]:
        """from_pretrained's dtype and attention implementation for this print. Inkling 2's transformers modeling runs
        eager attention only, a [rows, heads, length, length] score and bias plane per layer (42 GiB at 24k tokens);
        `inkling2_relative_flex` is Halo's kernel for it, the one its training runs, and needs Halo on the path."""
        import torch

        kw: dict[str, Any] = {"dtype": getattr(torch, self.dtype)}
        if self.attn_implementation == "inkling2_relative_flex":
            from halo.models.attention.inkling2_relative_flex import register_inkling2_relative_flex
            from halo.models.families.inkling2 import apply_inkling2_patches

            apply_inkling2_patches()
            kw["attn_implementation"] = register_inkling2_relative_flex()
        elif self.attn_implementation:
            kw["attn_implementation"] = self.attn_implementation
        return kw


def load_print(path: str | Path) -> Print:
    raw = yaml.safe_load(Path(path).read_text())
    missing = [k for k in REQUIRED if k not in raw]
    if missing:
        raise ValueError(f"{path}: missing keys {missing}")
    base, chat = raw["base"], raw["chat"]
    return Print(
        name=raw["name"],
        track=raw["track"],
        hub_id=base["hub_id"],
        revision=base.get("revision"),
        auto_class=base.get("auto_class", "AutoModelForCausalLM"),
        dtype=base.get("dtype", "bfloat16"),
        attn_implementation=base.get("attn_implementation"),
        eval_template_kwargs=chat.get("eval_template_kwargs", {}) or {},
        answer_prefill=chat.get("answer_prefill", "") or "",
        turn_end=chat.get("turn_end", "<|eot|>"),
        halo=raw["halo"],
        output=raw["output"],
        raw=raw,
        load_model_first=bool(base.get("load_model_first", False)),
        notices=tuple(base.get("notices", ("LICENSE", "USAGE_POLICY.md"))),
        tokenizer_subfolder=base.get("tokenizer_subfolder"),
        halo_load=bool(base.get("halo_load", False)),
        pipeline_device_map=base.get("pipeline_device_map", "cuda"),
        eval_tokens_per_batch=int(base.get("eval_tokens_per_batch", 24576)),
    )
