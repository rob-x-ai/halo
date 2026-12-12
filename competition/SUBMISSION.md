# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: baseten, white-circle
- Team lead: @rob-x-ai
- Branch of the public fork that holds the final code: ft-inkling

## What changed and why

Inkling 2 Mini, fine-tuned with Halo's SFT trainer (LoRA on the attention projections, loss on the answer turn only,
one H200) into a decision model, `kroonen-ai/kai-decider-26b-inkling2-mini`. It reads a state (text or JSON) and typed
questions (`choice`, `noul`, `score`) and returns a calibrated probability for every option, from the next-token
distribution over the option labels; it writes no text. It is the third print of one factory: the data
(`kroonen-ai/kai-decider-data`), recipe and eval are the ones of our ft-meta and ft-gemma entries, and the base model is
one YAML file (`kai-decider/prints/kai-decider-26b-inkling2-mini.yaml`) plus its Halo config. Every label comes from
gold data or construction; the teacher (Muse Spark Open on Baseten) only writes and filters scenario text.

transformers 5.24.1 runs Inkling 2 on eager attention only, and its score plane does not fit the longest test rows
(24,766 tokens). So the print sets Halo's `inkling2_relative_flex` attention, the kernel it trained with, and the eval
command puts this checkout's Halo on the path.

## Result

Decision score on the held-out test set: 73.56 for the base model (thinkingmachines/Inkling-2-Mini), 81.79
fine-tuned, in points from 0 to 100; the mean of 3 runs per side, one for each eval seed 0, 1 and 2; bf16 on one RTX PRO 6000 in the public Halo image. The 6,726 test rows are split by group from the
training rows; each model's per-type temperatures are fitted on the 1,886 calibration rows.

| Point | Base | Fine-tuned |
|---|---|---|
| Held-out micro accuracy, % | 77.99 | 86.19 |
| Held-out ECE (lower is better) | 0.0194 | 0.0083 |
| Typed Decisions test, accuracy | 0.673 | 0.717 |
| Typed Decisions test, KL from gold (lower is better) | 3.502 | 0.364 |
| OpenDecisions 1.0.1, Capability | 68.43 | 75.32 |
| DecisionPivot v1.1 core, pair accuracy | 14.7 | 28.6 |
| JevBench public tiers (231 items), accuracy % | 83.12 | 86.14 |
| BEV sample (4,000 items), accuracy % | 63.7 | 71.3 |

The public benchmarks are each scored with the benchmark's own scorer and are not in the training data. Per seed,
the decision score is 73.57, 73.68 and 73.42 for the base and 81.90, 81.73 and 81.75 fine-tuned. Every figure
is rounded against us: the fine-tune's accuracies down and error measures up, the base model's the other way.

## How to reproduce

```bash
cd kai-decider && PYTHONPATH=.. python -m kai_decider.eval.run --print prints/kai-decider-26b-inkling2-mini.yaml --model kroonen-ai/kai-decider-26b-inkling2-mini --fit-temperature-on calib --seed 0 --out /tmp/kai-eval.json
```

One GPU; 14 minutes on an RTX PRO 6000 in the Halo image, the model download included. Without `--model` it scores
the base model; `--seed 1` and `--seed 2`, which shuffle the order of the options, give the other two runs. The logs of the six runs are in `kai-decider/results/seeds/`. Training, from the root of the checkout (one GPU; we ran the same sft.py launch on one H200 on Hugging Face
Jobs, 760 steps in 4 h 53 min):

```bash
whitehalo launch sft kai-decider/configs/halo/sft-kai-decider-26b-inkling2-mini.yaml -n 1 -- --report_to=none
```

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

The training data recasts the annotations of these public datasets: [tasksource/tasksource-jev-typed-decisions](https://huggingface.co/datasets/tasksource/tasksource-jev-typed-decisions), [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k), [tomg-group-umd/DynaBench](https://huggingface.co/datasets/tomg-group-umd/DynaBench), [nvidia/Aegis-AI-Content-Safety-Dataset-2.0](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0), [ucberkeley-dlab/measuring-hate-speech](https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech), [google/civil_comments](https://huggingface.co/datasets/google/civil_comments), [PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77) and [clinc/clinc_oos](https://huggingface.co/datasets/clinc/clinc_oos). Muse Spark Open ([meta-models/Muse-Spark-Open-816B-A42B](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B), through the Baseten Model API) wrote and filtered the scenario text; it wrote no labels.

## Limits

The held-out set is in-distribution for the fine-tuned model. This print scores below our Gemma 4 31B print on the
held-out set and on every public benchmark, below our Muse Glimmer 30B print on the held-out set and on BEV, and well
below the strongest published decision models: DecisionPivot core pair accuracy 28.6, Typed Decisions 22nd of 48. The
Q8_0 GGUF drifts further from the bf16 model on long inputs than our other prints' files (Typed Decisions: top option
agrees on 94% of 200 questions, mean probability gap 0.035, same accuracy). Generation was not checked for this print,
and the same recipe lowered IFEval prompt-level strict accuracy from 90.3% to 71.7% on our Muse Glimmer 30B print.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rob-x-ai, 2026-12-05
