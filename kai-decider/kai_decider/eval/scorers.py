"""Scorers: each returns, per row, the option scores in the order the options were shown (one shuffle seed).

- HFCausalScorer: any chat model on transformers. It renders the row with the model's own chat template, appends
  the print's answer prefill, runs one forward and reads the logits of the option labels at the last position.
  No generation. Used for the base model, for every print, and in the judged eval command.
- StrandsScorer / PplxScorer: the published decision runtimes of the baselines, which return probabilities after
  their own shipped temperature. They get the same state, question and shown order.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ..render import answer_labels, render_messages
from ..schema import Row, permutation


class HFCausalScorer:
    returns = "logits"

    def __init__(self, model_id: str, print_cfg, revision: str | None = None, max_tokens_per_batch: int | None = None,
                 device: str = "cuda"):
        import torch
        import transformers

        self.torch = torch
        self.p = print_cfg
        self.tok = print_cfg.load_tokenizer(model_id, revision)
        cls = getattr(transformers, print_cfg.auto_class)
        kw = print_cfg.load_kwargs()
        if print_cfg.halo_load:
            from halo.model_loading.finalization import finalize_loaded_model
            from halo.model_loading.model_preparation import apply_family_patches

            # the patches stamp the config the model builds on, so the load must take this one
            kw["config"] = transformers.AutoConfig.from_pretrained(model_id, revision=revision)
            kw["attn_implementation"] = apply_family_patches(kw["config"], kw.get("attn_implementation"))
        self.model = cls.from_pretrained(model_id, revision=revision, device_map=device, **kw)
        if print_cfg.halo_load:
            finalize_loaded_model(self.model, weights_dir=model_id)
        self.model.eval()
        self.device = device
        self.budget = max_tokens_per_batch or print_cfg.eval_tokens_per_batch
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else (self.tok.eos_token_id or 0)
        self.labels = answer_labels(self.tok)
        self.label_ids = self._label_ids()

    def _prompt(self, row: Row, seed: int) -> str:
        msgs, _ = render_messages(row, seed, with_answer=False, labels=self.labels)
        text = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                            **self.p.eval_template_kwargs)
        return text + self.p.answer_prefill

    def _ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _label_ids(self) -> list[int]:
        """The token each label adds after a real prompt: must be exactly one token, or this print can't be scored."""
        probe = Row(id="probe", family="routing", subtask="probe", state="s", question="q", options=["x", "y"],
                    answer=0, group="probe", source="probe", license="n/a", label_method="gold")
        base = self._ids(self._prompt(probe, 0))
        out = []
        for L in self.labels:
            ids = self._ids(self._prompt(probe, 0) + L)
            if ids[:len(base)] != base or len(ids) != len(base) + 1:
                raise ValueError(f"{self.p.name}: label {L} is not one token after the answer prefill")
            out.append(ids[-1])
        return out

    def score(self, rows: list[Row], seed: int) -> list[np.ndarray]:
        torch = self.torch
        enc = [(i, self._ids(self._prompt(r, seed))) for i, r in enumerate(rows)]
        enc.sort(key=lambda x: len(x[1]))
        out: list[np.ndarray | None] = [None] * len(rows)
        i = 0
        while i < len(enc):
            j = i + 1
            while j < len(enc) and len(enc[j][1]) * (j - i + 1) <= self.budget:
                j += 1
            batch = enc[i:j]
            L = max(len(x[1]) for x in batch)
            ids = torch.full((len(batch), L), self.pad_id, dtype=torch.long)
            mask = torch.zeros((len(batch), L), dtype=torch.long)
            for b, (_, x) in enumerate(batch):
                ids[b, L - len(x):] = torch.tensor(x)
                mask[b, L - len(x):] = 1
            ids, mask = ids.to(self.device), mask.to(self.device)
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            with torch.inference_mode():
                try:
                    logits = self.model(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=1).logits
                except TypeError:
                    logits = self.model(input_ids=ids, attention_mask=mask).logits
            last = logits[:, -1, :].float()
            for b, (k, _) in enumerate(batch):
                n = len(rows[k].options)
                out[k] = last[b, self.label_ids[:n]].cpu().numpy()
            i = j
        return out  # type: ignore[return-value]

    def latency_ms(self, rows: list[Row], seed: int = 0) -> list[float]:
        torch = self.torch
        times = []
        for r in rows:
            x = torch.tensor([self._ids(self._prompt(r, seed))], device=self.device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                self.model(input_ids=x, logits_to_keep=1)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
        return times


def _request(row: Row, seed: int) -> tuple[dict[str, Any], list[int]]:
    perm = permutation(row, seed)
    so = row.meta.get("so")
    if so:  # a System One benchmark question goes in its native typed form
        state = row.state if so.get("state") is None else so["state"]
        return {"state": state, "questions": {"q": so["question"]}}, perm
    shown = [row.options[i] for i in perm]
    req = {"state": row.state, "questions": {"q": {"type": "choice", "instructions": row.question,
                                                   "criteria": {o: None for o in shown}}}}
    return req, perm


def _answer_probs(row: Row, ans: dict, perm: list[int]) -> np.ndarray:
    """A decider's answer to one question as probabilities in shown order."""
    so = row.meta.get("so")
    if not so:
        probs = ans["probabilities"]
        return np.array([probs[row.options[i]] for i in perm])
    keys, qtype = so["keys"], so["question"]["type"]
    probs = ans.get("probabilities") or {}
    if qtype == "noul":
        p = ans.get("noul")
        if p is None:
            p = probs.get("true", probs.get("yes", 0.5))
        canon = [float(p), 1.0 - float(p)]
    elif qtype == "score":
        levels = so["question"].get("criteria") or []
        canon = [float(probs.get(k, probs.get(levels[i] if i < len(levels) else k, 0.0))) for i, k in enumerate(keys)]
    else:
        canon = [float(probs.get(k, 0.0)) for k in keys]
    tot = sum(canon)
    canon = [c / tot for c in canon] if tot > 0 else [1.0 / len(keys)] * len(keys)
    return np.array([canon[i] for i in perm])


def _fits_or_uniform(fn, row: Row, seed: int, counter: list[str]) -> np.ndarray:
    """A prompt past a baseline's context window scores as a uniform guess, and its id is recorded for the report."""
    try:
        return fn(row, seed)
    except ValueError as e:
        if "context window" not in str(e) and "too long" not in str(e) and "max_length" not in str(e):
            raise
        counter.append(row.id)
        return np.full(len(row.options), 1.0 / len(row.options))


class StrandsScorer:
    returns = "probs"
    over_window: list[str]

    def __init__(self, model_id: str, device: str = "cuda"):
        from strands_decider.decision import is_model_checkpoint, load_decision_engine

        self.over_window = []

        # v2 checkpoints carry decision_config.json; v1 (lora/ + head.safetensors) goes through the
        # older engine, the same split the strands-decider CLI makes.
        if is_model_checkpoint(model_id):
            from strands_decider.core import Request

            self.Request = Request
            self.engine = load_decision_engine(model_id, device=device)
        else:
            from strands_decider.infer import load_engine
            from strands_decider.schema import SystemOneRequest

            self.Request = SystemOneRequest
            self.engine = load_engine(model_id, device=device)

    def _one(self, row: Row, seed: int) -> np.ndarray:
        req, perm = _request(row, seed)
        resp = self.engine.evaluate(self.Request.model_validate(req)).model_dump(exclude_none=True)
        return _answer_probs(row, resp["answers"]["q"], perm)

    def score(self, rows: list[Row], seed: int) -> list[np.ndarray]:
        return [_fits_or_uniform(self._one, r, seed, self.over_window) for r in rows]

    def latency_ms(self, rows: list[Row], seed: int = 0) -> list[float]:
        out = []
        for r in rows:
            t0 = time.perf_counter(); _fits_or_uniform(self._one, r, seed, []); out.append((time.perf_counter() - t0) * 1000)
        return out


class PplxScorer:
    returns = "probs"

    def __init__(self, model_id: str, device: str = "cuda"):
        import sys
        from pathlib import Path

        from huggingface_hub import snapshot_download

        self.over_window: list[str] = []
        ckpt = Path(snapshot_download(model_id))
        sys.path.insert(0, str(ckpt / "source" / "src"))
        from pplx_decider import Decider  # noqa: E402

        self.decider = Decider.from_pretrained(ckpt, device=device)

    def _one(self, row: Row, seed: int) -> np.ndarray:
        req, perm = _request(row, seed)
        return _answer_probs(row, self.decider.decide(req)["answers"]["q"], perm)

    def score(self, rows: list[Row], seed: int) -> list[np.ndarray]:
        return [_fits_or_uniform(self._one, r, seed, self.over_window) for r in rows]

    def latency_ms(self, rows: list[Row], seed: int = 0) -> list[float]:
        out = []
        for r in rows:
            t0 = time.perf_counter(); _fits_or_uniform(self._one, r, seed, []); out.append((time.perf_counter() - t0) * 1000)
        return out


class PipelineScorer:
    """A model through transformers' `pipeline("decision")`, as its users run it: with the decision.json and
    decision_template.jinja of its repo, or transformers' generic prompt for a model without them."""

    returns = "probs"

    def __init__(self, model_id: str, auto_class: str | None = None, device: str = "cuda"):
        """`auto_class` loads the model with that class and hands the pipeline the model, as a user must where
        transformers maps the model type to a decision head the checkpoint does not ship (gemma4: JevForDecision)."""
        import torch
        import transformers

        self.over_window: list[str] = []
        if auto_class:
            model = getattr(transformers, auto_class).from_pretrained(model_id, dtype=torch.bfloat16, device_map=device)
            self.pipe = transformers.pipeline("decision", model=model, tokenizer=model_id)
        else:
            self.pipe = transformers.pipeline("decision", model=model_id, dtype=torch.bfloat16, device_map=device)

    def _one(self, row: Row, seed: int) -> np.ndarray:
        req, perm = _request(row, seed)
        return _answer_probs(row, self.pipe(req)["q"], perm)

    def score(self, rows: list[Row], seed: int) -> list[np.ndarray]:
        return [self._one(r, seed) for r in rows]

    def latency_ms(self, rows: list[Row], seed: int = 0) -> list[float]:
        out = []
        for r in rows:
            t0 = time.perf_counter(); self._one(r, seed); out.append((time.perf_counter() - t0) * 1000)
        return out


class SystemOneHTTPScorer:
    """Any server of POST /v1/systemone (Ollama, llama-server, transformers serve, vLLM), sent the request as is."""

    returns = "probs"

    def __init__(self, url: str, model: str, timeout: float = 600.0):
        self.url, self.model, self.timeout = url, model, timeout
        self.over_window: list[str] = []

    def _post(self, req: dict) -> dict:
        import json
        import urllib.request

        body = json.dumps({"model": self.model, **req}).encode()
        r = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=self.timeout) as resp:
            return json.loads(resp.read())

    def _one(self, row: Row, seed: int) -> np.ndarray:
        req, perm = _request(row, seed)
        return _answer_probs(row, self._post(req)["answers"]["q"], perm)

    def score(self, rows: list[Row], seed: int) -> list[np.ndarray]:
        return [self._one(r, seed) for r in rows]

    def latency_ms(self, rows: list[Row], seed: int = 0) -> list[float]:
        out = []
        for r in rows:
            t0 = time.perf_counter(); self._one(r, seed); out.append((time.perf_counter() - t0) * 1000)
        return out
