# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-31B-it
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, baseten, white-circle
- Team lead: @rob-x-ai
- Branch of the public fork that holds the final code: ft-gemma

## What changed and why

Gemma 4 31B, fine-tuned with Halo's SFT trainer (LoRA, loss on the answer turn only) into a decision model,
`kroonen-ai/kai-decider-31b-gemma4`. It reads a state (text or JSON) and typed questions (`choice`, `noul`, `score`) and
returns a calibrated probability for every option, from the next-token distribution over the option labels; it writes
no text. It is the second print of one factory: the data (`kroonen-ai/kai-decider-data`), recipe and eval are the ones
of our ft-meta entry, and the base model is one YAML file (`kai-decider/prints/kai-decider-31b-gemma4.yaml`) plus its
Halo config. Every label comes from gold data or construction; the teacher (Muse Spark Open on Baseten) only writes
and filters scenario text.

## Result

Decision score on the held-out test set: 78.89 for the base model (google/gemma-4-31B-it), 84.01 fine-tuned, in
points from 0 to 100; seed 0, one run each, bf16 on one H200. The 6,726 test rows are split by group from the
training rows; each model's per-type temperatures are fitted on the 1,886 calibration rows.

| Point | Base | Fine-tuned |
|---|---|---|
| Held-out micro accuracy, % | 83.59 | 88.26 |
| Held-out ECE (lower is better) | 0.05339 | 0.0106 |
| Typed Decisions test, accuracy | 0.742 | 0.732 |
| Typed Decisions test, KL from gold (lower is better) | 0.325 | 0.522 |
| OpenDecisions 1.0.1, Capability | 75.04 | 82.52 |
| DecisionPivot v1.1 core, pair accuracy | 28.6 | 47.2 |
| JevBench public tiers (231 items), accuracy % | 86.15 | 89.17 |
| BEV sample (4,000 items), accuracy % | 73.75 | 76.3 |

The public benchmarks are each scored with the benchmark's own scorer and are not in the training data. Typed
Decisions is the one slowdown: the fine-tune scores below the base model there, in accuracy and in KL.

The eval command run again in the public Halo image (halo:hopper-1.3.0, one H200, no token) gives 84.17, micro
accuracy 88.269 and ECE 0.0091 for the fine-tune: 50 of the 6,726 test rows sit on a near-tie in the bf16 logits and
flip between that image and ours. Each fine-tuned figure above is the less favourable of the two runs.

## How to reproduce

```bash
cd kai-decider && python -m kai_decider.eval.run --print prints/kai-decider-31b-gemma4.yaml --model kroonen-ai/kai-decider-31b-gemma4 --fit-temperature-on calib --seed 0 --out /tmp/kai-eval.json
```

One GPU; 11 minutes on an H200 in the Halo image, the model download included. Without `--model` it scores the base model. Training, from the root of the checkout
(8 GPUs; we ran the same launch on 8 B200s on Modal):

```bash
whitehalo launch sft kai-decider/configs/halo/sft-kai-decider-31b-gemma4.yaml -n 8 -- --report_to=none
```

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

The training data recasts the annotations of these public datasets: [tasksource/tasksource-jev-typed-decisions](https://huggingface.co/datasets/tasksource/tasksource-jev-typed-decisions), [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k), [tomg-group-umd/DynaBench](https://huggingface.co/datasets/tomg-group-umd/DynaBench), [nvidia/Aegis-AI-Content-Safety-Dataset-2.0](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0), [ucberkeley-dlab/measuring-hate-speech](https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech), [google/civil_comments](https://huggingface.co/datasets/google/civil_comments), [PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77) and [clinc/clinc_oos](https://huggingface.co/datasets/clinc/clinc_oos). Muse Spark Open ([meta-models/Muse-Spark-Open-816B-A42B](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B), through the Baseten Model API) wrote and filtered the scenario text; it wrote no labels.

## Limits

The held-out set is in-distribution for the fine-tuned model. On Typed Decisions the fine-tune is below the base
model (accuracy 0.732 against 0.742, KL 0.522 against 0.325). On the five public benchmarks it is ahead of our ft-meta
print but behind the strongest published decision models of its size. transformers 5.26 maps the `gemma4` model type to a
decision head the checkpoint does not ship, so `pipeline("decision")` needs the model loaded first (the model card
shows how).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rob-x-ai, 2026-12-05
