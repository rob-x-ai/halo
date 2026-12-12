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

Decision score on the held-out test set: 72.93 for the base model (meta-models/Muse-Glimmer-30B), 84.11 fine-tuned,
in points from 0 to 100; the mean of 3 runs per side, one for each eval seed 0, 1 and 2;
bf16 on one RTX PRO 6000 in the public Halo image. The 6,726 test rows are split by group from the training rows;
each model's per-type temperatures are fitted on the 1,886 calibration rows.

| Point | Base | Fine-tuned |
|---|---|---|
| Held-out micro accuracy, % | 77.78 | 88.44 |
| Held-out ECE (lower is better) | 0.0517 | 0.0085 |
| Typed Decisions test, accuracy | 0.678 | 0.711 |
| Typed Decisions test, KL from gold (lower is better; base at temperature 1.0) | 0.3484 | 0.3792 |
| OpenDecisions 1.0.1, Capability | 70.10 | 73.90 |
| DecisionPivot v1.1 core, pair accuracy | 3.7 | 25.0 |
| JevBench public tiers (231 items), accuracy % | 80.09 | 86.14 |
| BEV sample (4,000 items), accuracy % | 61.08 | 71.75 |

The public benchmarks are each scored with the benchmark's own scorer and are not in the training data. Typed
Decisions KL is the one slowdown. Per seed, the decision score is 72.97, 72.77 and 73.07 for the base and 84.11, 84.12
and 84.09 fine-tuned. The base's fitted temperatures raise its held-out ECE; at temperature 1.0 it is 0.0368. Every
figure is rounded against us: the fine-tune's accuracies down and error measures up, the base model's the other way.

## How to reproduce

```bash
cd kai-decider && python -m kai_decider.eval.run --print prints/kai-decider-30b-glimmer.yaml --model kroonen-ai/kai-decider-30b-glimmer --fit-temperature-on calib --seed 0 --out /tmp/kai-eval.json
```

One GPU; 13 minutes on an RTX PRO 6000 in the Halo image, the model download included. Without `--model` it scores the base model; `--seed 1` and `--seed 2`, which shuffle the order of the options, give the other two runs. The logs of the six runs are in `kai-decider/results/seeds/`. Training, from the root of the checkout
(8 GPUs; we ran the same launch on 8 B200s on Modal):

```bash
whitehalo launch sft kai-decider/configs/halo/sft-kai-decider-30b-glimmer.yaml -n 8 -- --report_to=none
```

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

The training data recasts the annotations of these public datasets: [tasksource/tasksource-jev-typed-decisions](https://huggingface.co/datasets/tasksource/tasksource-jev-typed-decisions), [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k), [tomg-group-umd/DynaBench](https://huggingface.co/datasets/tomg-group-umd/DynaBench), [nvidia/Aegis-AI-Content-Safety-Dataset-2.0](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0), [ucberkeley-dlab/measuring-hate-speech](https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech), [google/civil_comments](https://huggingface.co/datasets/google/civil_comments), [PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77) and [clinc/clinc_oos](https://huggingface.co/datasets/clinc/clinc_oos). Muse Spark Open ([meta-models/Muse-Spark-Open-816B-A42B](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B), through the Baseten Model API) wrote and filtered the scenario text; it wrote no labels.

## Limits

The held-out set is in-distribution for the fine-tuned model. On Typed Decisions the fine-tune's KL from the gold
distributions is above the base model's (0.3792 against 0.3484), while its accuracy is higher. On the five public
benchmarks it is behind the strongest published decision models of its size. In generation the fine-tune follows
written instructions less well than the base model: IFEval prompt-level strict accuracy falls from 90.3% to 71.7%, so
the base model is the one to use for chat.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rob-x-ai, 2026-12-05
