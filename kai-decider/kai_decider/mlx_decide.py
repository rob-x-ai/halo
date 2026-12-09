"""Decisions from a print's MLX conversion: transformers' DecisionConfig builds the prompts from the repo's decision.json
and decision_template.jinja and turns the label logits into answers, as pipeline("decision") does; mlx-lm runs the
forward pass. The MLX model cards show this module's code below the docstring (kai_decider.cards)."""
import mlx.core as mx
import numpy as np
import torch
from mlx_lm import load
from transformers import AutoTokenizer
from transformers.decision import DecisionConfig, label_token_ids
from transformers.decision.modeling_utils import process_scores


def load_decider(path):
    model, _ = load(path)
    return model, AutoTokenizer.from_pretrained(path), DecisionConfig.from_pretrained(path)


def decide(model, tokenizer, config, request):
    answers = {}
    for inputs, questions in config.prepare_inputs(request, tokenizer):
        marks = inputs.pop("marks")
        input_ids = inputs["input_ids"]
        logits = model(mx.array(input_ids.numpy()))[0]  # the label logits sit at the token before each mark
        rows = torch.from_numpy(np.array(logits[mx.array((marks - 1).numpy())].astype(mx.float32)))
        scores = [rows[i, label_token_ids(tokenizer, tuple(q.labels))] for i, q in enumerate(questions)]
        scores = process_scores(config, input_ids, marks, questions, scores)
        answers |= {q.name: q.answer(s.softmax(-1).tolist()) for q, s in zip(questions, scores, strict=True)}
    return answers
