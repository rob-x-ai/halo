# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.8-27B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: baseten, white-circle
- Team lead: @rob-x-ai
- Branch of the public fork that holds the final code: ft-hf

## What changed and why

Qwen3.8 27B, fine-tuned with Halo's SFT trainer (LoRA on the attention, linear-attention and MLP projections, loss on
the answer turn only, one RTX PRO 6000) into a decision model, `kroonen-ai/kai-decider-27b-qwen3.8`. It reads a state
(text or JSON) and typed questions (`choice`, `noul`, `score`) and returns a calibrated probability for every option,
from the next-token distribution over the option labels; it writes no text. It is one print of one factory: the data
(`kroonen-ai/kai-decider-data`), recipe and eval are the ones of our ft-meta, ft-gemma and ft-inkling entries, and the
base model is one YAML file (`kai-decider/prints/kai-decider-27b-qwen3.8.yaml`) plus its Halo config. Every label
comes from gold data or construction; the teacher (Muse Spark Open on Baseten) only writes and filters scenario text.

## Result

Decision score on the held-out test set: 76.69 for the base model (Qwen/Qwen3.8-27B), 84.68 fine-tuned, in points
from 0 to 100; the mean of 3 runs per side, one for each eval seed 0, 1 and 2; bf16 on
one RTX PRO 6000 in the public Halo image. The 6,726 test rows are split by group from the training rows; each model's
per-type temperatures are fitted on the 1,886 calibration rows.

| Point | Base | Fine-tuned |
|---|---|---|
| Held-out micro accuracy, % | 81.18 | 88.86 |
| Held-out ECE (lower is better) | 0.0338 | 0.0102 |
| Typed Decisions test, accuracy | 0.707 | 0.725 |
| Typed Decisions test, KL from gold (lower is better) | 0.443 | 0.751 |
| OpenDecisions 1.0.1, Capability | 73.00 | 79.90 |
| DecisionPivot v1.1 core, pair accuracy | 16.0 | 38.8 |
| JevBench public tiers (231 items), accuracy % | 81.82 | 87.01 |
| BEV sample (4,000 items), accuracy % | 67.5 | 77.3 |

The public benchmarks are each scored with the benchmark's own scorer and are not in the training data. Per seed,
the decision score is 76.39, 76.72 and 76.97 for the base and 84.67, 84.69 and 84.69 fine-tuned. Every figure
is rounded against us: the fine-tune's accuracies down and error measures up, the base model's the other way.

## How to reproduce

```bash
cd kai-decider && python -m kai_decider.eval.run --print prints/kai-decider-27b-qwen3.8.yaml --model kroonen-ai/kai-decider-27b-qwen3.8 --fit-temperature-on calib --seed 0 --out /tmp/kai-eval.json
```

One GPU; 14 minutes on an RTX PRO 6000 in the Halo image, the model download included. Without `--model` it
scores the base model; `--seed 1` and `--seed 2`, which shuffle the order of the options, give the other two runs. The logs of the six runs are in `kai-decider/results/seeds/`. Training, from the root of the checkout (one GPU; we ran the same sft.py launch on one RTX PRO
6000 on AWS EC2, 714 steps in 7 h 24 min):

```bash
whitehalo launch sft kai-decider/configs/halo/sft-kai-decider-27b-qwen3.8.yaml -n 1 -- --report_to=none
```

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

The training data recasts the annotations of these public datasets: [tasksource/tasksource-jev-typed-decisions](https://huggingface.co/datasets/tasksource/tasksource-jev-typed-decisions), [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k), [tomg-group-umd/DynaBench](https://huggingface.co/datasets/tomg-group-umd/DynaBench), [nvidia/Aegis-AI-Content-Safety-Dataset-2.0](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0), [ucberkeley-dlab/measuring-hate-speech](https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech), [google/civil_comments](https://huggingface.co/datasets/google/civil_comments), [PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77) and [clinc/clinc_oos](https://huggingface.co/datasets/clinc/clinc_oos). Muse Spark Open ([meta-models/Muse-Spark-Open-816B-A42B](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B), through the Baseten Model API) wrote and filtered the scenario text; it wrote no labels.

## Limits

The held-out set is in-distribution for the fine-tuned model. On Typed Decisions the fine-tune's KL from the gold
distributions is above the base model's (0.751 against 0.443), while its accuracy is higher. This print scores below
our Gemma 4 31B print on OpenDecisions, DecisionPivot and JevBench, and below the strongest published decision models:
Typed Decisions 22nd of 48, OpenDecisions 11th of 26, DecisionPivot 14th of 28. On vLLM 0.35.0 and SGLang 1.0.0, which
render their own decision prompt, the top option differs from transformers' on up to 13% of Typed Decisions questions,
bf16 and NVFP4 alike.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rob-x-ai, 2026-12-05
