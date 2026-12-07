"""The Qwen4 view's config rewrite and the adapter rename Halo's streaming merge needs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from kai_decider.prints import load_print
from kai_decider.qwen4_view import as_exp_config, composite_adapter
from safetensors.torch import load_file, save_file


def test_config_takes_qwen4_exp_names_and_drops_the_526_mtp_fields():
    release = {"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"],
               "text_config": {"model_type": "qwen4_moe_text", "num_mtp_layers": 1, "mtp_layer_types": ["full_attention"],
                               "mtp_num_hidden_layers": 1, "hidden_size": 2048},
               "vision_config": {"model_type": "qwen4_moe_vision", "depth": 27}}
    c = as_exp_config(release)
    assert (c["model_type"], c["architectures"]) == ("qwen4_exp", ["Qwen4ExpForConditionalGeneration"])
    assert c["text_config"] == {"model_type": "qwen4_exp_text", "mtp_num_hidden_layers": 1, "hidden_size": 2048}
    assert c["vision_config"] == {"model_type": "qwen4_exp_vision", "depth": 27}
    assert release["model_type"] == "qwen4_moe" and "num_mtp_layers" in release["text_config"]


def test_adapter_moves_to_the_composite_names(tmp_path):
    src, out = tmp_path / "adapter", tmp_path / "out"
    src.mkdir()
    keys = ["base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight",
            "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight"]
    save_file({k: torch.full((2, 2), float(i)) for i, k in enumerate(keys)}, src / "adapter_model.safetensors")
    (src / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "/scratch/qwen4-view"}))
    assert composite_adapter(src, out) == 2
    got = load_file(out / "adapter_model.safetensors")
    assert sorted(got) == ["base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A.weight",
                           "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight"]
    assert float(got["base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight"][0, 0]) == 1.0
    assert json.loads((out / "adapter_config.json").read_text())["base_model_name_or_path"] == "/scratch/qwen4-view"


def test_adapter_outside_the_decoder_layers_is_refused(tmp_path):
    src = tmp_path / "adapter"
    src.mkdir()
    save_file({"base_model.model.lm_head.lora_A.weight": torch.zeros(2, 2)}, src / "adapter_model.safetensors")
    with pytest.raises(ValueError, match="outside the decoder layers"):
        composite_adapter(src, tmp_path / "out")


def test_eval_batch_budget_comes_from_the_print():
    prints = Path(__file__).resolve().parent.parent / "prints"
    assert load_print(prints / "kai-decider-27b-qwen3.8.yaml").eval_tokens_per_batch == 8192
    assert load_print(prints / "kai-decider-35b-qwen4.yaml").eval_tokens_per_batch == 8192
    assert load_print(prints / "kai-decider-31b-gemma4.yaml").eval_tokens_per_batch == 24576
