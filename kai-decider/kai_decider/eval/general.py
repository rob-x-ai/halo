"""General-capability regression check: the same model before and after a print's fine-tune, on public data.

    python -m kai_decider.eval.general --print prints/kai-decider-30b-glimmer.yaml --model <hub id or path> --out out.json

- IFEval (google/IFEval, 541 prompts): free generation with the print's chat settings, greedy, graded by
  lm-eval's instruction checkers (prompt- and instruction-level, strict and loose). It shows whether the model still
  follows instructions and writes normal answers, not a bare letter.
- MMLU (cais/mmlu, 1,000 test questions, fixed sample): the letter after a plain multiple-choice prompt, read from
  logits as the decision scorer does, without the decision system prompt. It shows knowledge kept.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from ..prints import load_print
from ..schema import LETTERS

MMLU_N = 1000


def answer_text(raw: str, turn_end: str) -> tuple[str, bool]:
    """The user-facing answer of one generated turn, and whether the turn ended (`turn_end`) inside the budget."""
    ended = turn_end in raw
    body = raw.split(turn_end)[0]
    # the answer follows Muse's analysis, Gemma's thought, Inkling's text-content marker, Qwen's think block
    for marker in ("to=user<|message|>", "<|message|>", "<channel|>", "<|content_text|>", "</think>"):
        if marker in body:
            body = body.rsplit(marker, 1)[1]
            break
    for tok in ("<|eom|>", "<|end_of_text|>", "<|start|>", "<|end_message|>", "<|message_model|>", "<|endoftext|>"):
        body = body.replace(tok, "")
    return body.strip(), ended


class Generator:
    def __init__(self, model_id: str, pc, device: str = "cuda"):
        import torch
        import transformers

        self.torch, self.p, self.device = torch, pc, device
        revision = pc.revision if model_id == pc.hub_id else None  # the base model as the print trained on it
        self.tok = pc.load_tokenizer(model_id)
        self.model = getattr(transformers, pc.auto_class).from_pretrained(
            model_id, revision=revision, device_map=device, **pc.load_kwargs())
        self.model.eval()
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        end = self.tok.convert_tokens_to_ids(pc.turn_end)
        if end is None or end == self.tok.unk_token_id:
            raise ValueError(f"the tokenizer of {model_id} has no {pc.turn_end!r} token (the print's chat.turn_end)")
        self.stop = [i for i in (end, self.tok.eos_token_id) if i is not None]
        # a template that writes no generation prompt (Inkling 2) leaves the model turn to open: the print's own opener
        probe = [{"role": "user", "content": "x"}]
        writes_prompt = self._render(probe, True) != self._render(probe, False)
        self.turn_open = "" if writes_prompt else pc.halo["assistant_message_template"]

    def _render(self, messages: list[dict], generation_prompt: bool) -> str:
        return self.tok.apply_chat_template(messages, add_generation_prompt=generation_prompt, tokenize=False,
                                            **self.p.eval_template_kwargs)

    def prompt_ids(self, messages: list[dict], open_turn: bool = False) -> list[int]:
        text = self._render(messages, True) + (self.turn_open if open_turn else "")
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _left_pad(self, seqs: list[list[int]]):
        torch = self.torch
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), self.pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for b, x in enumerate(seqs):
            ids[b, L - len(x):] = torch.tensor(x)
            mask[b, L - len(x):] = 1
        return ids.to(self.device), mask.to(self.device)

    def generate(self, prompts: list[list[dict]], max_new_tokens: int, batch: int) -> list[str]:
        enc = sorted(((i, self.prompt_ids(m, open_turn=True)) for i, m in enumerate(prompts)),
                     key=lambda x: len(x[1]))
        out: list[str] = [""] * len(prompts)
        for s in range(0, len(enc), batch):
            chunk = enc[s:s + batch]
            ids, mask = self._left_pad([x for _, x in chunk])
            with self.torch.inference_mode():
                gen = self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                                          do_sample=False, eos_token_id=self.stop, pad_token_id=self.pad)
            for b, (k, _) in enumerate(chunk):
                out[k] = self.tok.decode(gen[b, ids.shape[1]:], skip_special_tokens=False)
            print(f"generated {min(s + batch, len(enc))}/{len(enc)}", flush=True)
        return out

    def letter_logits(self, prompts: list[list[dict]], n_opts: list[int], batch: int = 32) -> list[np.ndarray]:
        torch = self.torch
        letter_ids = [self.tok(L, add_special_tokens=False)["input_ids"][-1] for L in LETTERS]
        enc = [self.prompt_ids(m) + self.tok(self.p.answer_prefill, add_special_tokens=False)["input_ids"]
               for m in prompts]
        out = []
        for s in range(0, len(enc), batch):
            ids, mask = self._left_pad(enc[s:s + batch])
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            with torch.inference_mode():
                logits = self.model(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=1).logits
            last = logits[:, -1, :].float().cpu().numpy()
            out += [last[b, letter_ids[:n_opts[s + b]]] for b in range(len(last))]
        return out


def ifeval(g: Generator, max_new_tokens: int, batch: int, limit: int | None) -> dict:
    from datasets import load_dataset
    from lm_eval.tasks.ifeval.utils import process_results

    docs = list(load_dataset("google/IFEval", split="train"))[:limit]
    raw = g.generate([[{"role": "user", "content": d["prompt"]}] for d in docs], max_new_tokens, batch)
    keys = ("prompt_level_strict_acc", "prompt_level_loose_acc")
    agg: dict[str, list] = {k: [] for k in (*keys, "inst_level_strict_acc", "inst_level_loose_acc")}
    rows, unended, letters = [], 0, 0
    for d, r in zip(docs, raw):
        ans, ended = answer_text(r, g.p.turn_end)
        unended += not ended
        letters += len(ans) <= 2 and ans[:1] in LETTERS
        res = process_results(d, [ans])
        for k in keys:
            agg[k].append(float(res[k]))
        agg["inst_level_strict_acc"] += [float(x) for x in res["inst_level_strict_acc"]]
        agg["inst_level_loose_acc"] += [float(x) for x in res["inst_level_loose_acc"]]
        rows.append({"key": d["key"], "answer": ans, "raw": r, "ended": ended, **{k: res[k] for k in keys}})
    return {"n": len(docs), **{k: float(np.mean(v)) for k, v in agg.items()},
            "unended": unended, "bare_letter_answers": letters,
            "mean_answer_chars": float(np.mean([len(x["answer"]) for x in rows])), "rows": rows}


def mmlu(g: Generator) -> dict:
    from datasets import load_dataset

    ds = list(load_dataset("cais/mmlu", "all", split="test"))
    docs = random.Random(0).sample(ds, MMLU_N)
    prompts = [[{"role": "user", "content": d["question"] + "\n\n" +
                 "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(d["choices"])) +
                 "\n\nAnswer with the letter of the correct option."}] for d in docs]
    logits = g.letter_logits(prompts, [len(d["choices"]) for d in docs])
    correct = [int(np.argmax(lg)) == d["answer"] for lg, d in zip(logits, docs)]
    return {"n": len(docs), "accuracy": float(np.mean(correct))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", dest="print_path", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="IFEval prompts, for a quick check")
    a = ap.parse_args()

    pc = load_print(a.print_path)
    g = Generator(a.model, pc)
    t0 = time.time()
    res = {"model": a.model, "print": pc.name, "template_kwargs": pc.eval_template_kwargs,
           "max_new_tokens": a.max_new_tokens, "mmlu": mmlu(g), "ifeval": ifeval(g, a.max_new_tokens, a.batch, a.limit)}
    res["minutes"] = (time.time() - t0) / 60
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    ie = res["ifeval"]
    print(json.dumps({"model": a.model, "mmlu": round(res["mmlu"]["accuracy"] * 100, 2),
                      "ifeval_prompt_strict": round(ie["prompt_level_strict_acc"] * 100, 2),
                      "ifeval_inst_strict": round(ie["inst_level_strict_acc"] * 100, 2),
                      "unended": ie["unended"], "bare_letters": ie["bare_letter_answers"]}))


if __name__ == "__main__":
    main()
