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
        eval_template_kwargs=chat.get("eval_template_kwargs", {}) or {},
        answer_prefill=chat.get("answer_prefill", "") or "",
        turn_end=chat.get("turn_end", "<|eot|>"),
        halo=raw["halo"],
        output=raw["output"],
        raw=raw,
        load_model_first=bool(base.get("load_model_first", False)),
        notices=tuple(base.get("notices", ("LICENSE", "USAGE_POLICY.md"))),
    )
