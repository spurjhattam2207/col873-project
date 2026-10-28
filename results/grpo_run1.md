# GRPO run 1 (OpenCoder-1.5B, MBPP-train, 300 steps)

Setup: head SFT 9 epochs in the kernel, then 300 steps of 4 prompts x 8 rollouts, temp 1.0,
lr 5e-5, delta 2, gamma 0.5, reward = unit-test pass + clip(z/4, 0, 1) when the code parses.
Wall time 131 min on one T4 (about 25 s per step, 19 s of it generation).

## Training curve (mean over 25-step blocks, rollouts under the watermark)

| steps | reward | pass | parses | z | scored tokens T | length |
|---|---|---|---|---|---|---|
| 1-25 | 0.91 | 0.47 | 0.83 | 1.80 | 4.8 | 59 |
| 51-75 | 0.86 | 0.47 | 0.85 | 1.57 | 3.8 | 69 |
| 101-125 | 1.17 | 0.60 | 0.87 | 2.40 | 8.1 | 63 |
| 151-175 | 1.20 | 0.47 | 0.83 | 3.73 | 20.6 | 60 |
| 201-225 | 1.23 | 0.47 | 0.83 | 4.31 | 27.7 | 64 |
| 276-300 | 1.29 | 0.50 | 0.84 | 4.65 | 31.0 | 67 |

z rises from 1.8 to 4.6 and pass rate on the training prompts stays flat. Most of the z gain
comes with T rising 6x: the switch learns to fire on more positions.

## Null audit of the trained head (CPU, scripts/audit_head.py, no watermark in the text)

| text | dedupe | mean z | frac z > 4 | mean T |
|---|---|---|---|---|
| HumanEval human solutions | no | 9.62 | 1.00 | 128 |
| HumanEval base-model samples | no | 9.80 | 1.00 | 132 |
| MBPP human solutions | no | 5.24 | 0.69 | 34 |
| MBPP base-model samples | no | 4.90 | 0.62 | 31 |

The training reward z (4.65 on watermarked rollouts) is the same as the z of plain human or
unwatermarked MBPP code (4.9 to 5.2). So the RL stage taught the head to flag any code, not to
separate watermarked from unwatermarked text. At threshold 4 the false positive rate on human
code is 100% (HumanEval) and 69% (MBPP). Cause: the green list is the head's own top half, and a
head trained to predict code tokens has the likely next token in its top half whatever the
sampler did; the reward measures z but never compares against text sampled without the bias.

## Detection of watermarked generations (scripts/eval_head_det.py, kernel col873-head-eval)

Generated with the step-300 head at delta 2 (plain top-k green list, temp 0.2, n=5), detected on
the first sample per problem; negatives are the cached base-model samples and the human solutions.
Bootstrap 95% CI over problems.

| benchmark | pass@1 wm / base | AUROC vs model negatives | AUROC vs human | TPR@1% FPR | mean z wm / model / human |
|---|---|---|---|---|---|
| HumanEval | 66.1 / 66.6 | 0.498 [0.486, 0.510] | 0.513 [0.496, 0.531] | 0.012 | 9.75 / 9.80 / 9.62 |
| MBPP-test | 55.5 / 55.5 | 0.502 [0.491, 0.514] | 0.430 [0.408, 0.453] | 0.006 | 4.86 / 4.90 / 5.24 |

Result: AUROC is chance. Pass@1 does not move either, which is the tell: the bias changes
nothing about what is sampled. Mechanism: the head's top half already holds the LM's likely
tokens, so adding delta to it leaves the sampling distribution almost unchanged, and z is just
"how code-like is this text". GRPO raised z by making the switch fire more (T 5 to 31) and by
making green lists agree with the LM more; both raise z on every piece of code equally.
This is a negative result for the reward as written (z of the watermarked sample alone), not yet
for CodeTracer as published; their reward and detector may differ in ways we did not reproduce
(see results/audit.md for what we could and could not check).

## Correction (28 Oct): completion-only scoring

The tables above scored HumanEval as prompt + completion. The prompt is human text and the plan says to
score extracted code only, so these numbers were inflated for HumanEval (MBPP was already completion-only).
Rescored on completions (results/raw/audit_comp.log, det_comp.log):

| HumanEval, step-300 head | mean z | frac z > 4 |
|---|---|---|
| human solutions | 4.91 | 0.70 |
| base-model samples | 5.01 | 0.65 |

AUROC vs model negatives 0.504 [0.480, 0.528], vs human 0.501. So the false positive rate on HumanEval human code is
70%, not 100%, and the AUROC conclusion (chance) is unchanged. Use these numbers, not the prompt-inclusive ones.
