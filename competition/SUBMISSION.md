# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, baseten, white-circle
- Team lead: @rob-x-ai
- Branch of the public fork that holds the final code: work

## What changed and why

Muse Glimmer 30B, fine-tuned with Halo's SFT trainer (LoRA, loss on the answer turn only) into a decision model,
`kroonen-ai/kai-decider-30b-glimmer`. It reads a state (text or JSON) and typed questions (`choice`, `noul`, `score`) and
returns a calibrated probability for every option, from the next-token distribution over the option labels; it writes
no text. The data (`kroonen-ai/kai-decider-data`), recipe and eval are shared by every base model; this one is a YAML
file (`kai-decider/prints/kai-decider-30b-glimmer.yaml`) plus its Halo config. Every label comes from gold data or
construction; the teacher (Muse Spark Open on Baseten) only writes and filters scenario text.

## Result

Decision score on the held-out test set: 72.94 for the base model (meta-models/Muse-Glimmer-30B), 84.13 fine-tuned,
in points from 0 to 100; seed 0, one run each, bf16 on one H200. The 6,726 test rows are split by group from the
training rows; the fine-tune's per-type temperatures are fitted on the 1,886 calibration rows, and the base runs at
temperature 1.0, which changes no accuracy.

| Point | Base | Fine-tuned |
|---|---|---|
| Held-out micro accuracy, % | 77.70 | 88.37 |
| Held-out ECE (lower is better; base at temperature 1.0) | 0.03688 | 0.00819 |
| Typed Decisions test, accuracy | 0.678 | 0.711 |
| Typed Decisions test, KL from gold (lower is better; base at temperature 1.0) | 0.3484 | 0.3792 |
| OpenDecisions 1.0.1, Capability | 70.10 | 73.90 |
| DecisionPivot v1.1 core, pair accuracy | 3.7 | 25.0 |
| JevBench public tiers (231 items), accuracy % | 80.09 | 86.14 |
| BEV sample (4,000 items), accuracy % | 61.08 | 71.75 |

The public benchmarks are each scored with the benchmark's own scorer and are not in the training data. Typed
Decisions KL is the one slowdown.

## How to reproduce

```bash
cd kai-decider && python -m kai_decider.eval.run --print prints/kai-decider-30b-glimmer.yaml --model kroonen-ai/kai-decider-30b-glimmer --fit-temperature-on calib --seed 0 --out /tmp/kai-eval.json
```

One GPU, measured on an H200; the run was not timed. Without `--model` it scores the base model. Training, from the checkout's root on
the Halo image (8 GPUs; we ran it on 8 B200s on Modal):

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node=8 scripts/training/sft.py kai-decider/configs/halo/sft-kai-decider-30b-glimmer.yaml
```

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

The held-out set is in-distribution for the fine-tuned model. On Typed Decisions the fine-tune's KL from the gold
distributions is above the base model's (0.3792 against 0.3484), while its accuracy is higher. On the five public
benchmarks it is behind the strongest published decision models of its size.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rob-x-ai, 2026-12-05
