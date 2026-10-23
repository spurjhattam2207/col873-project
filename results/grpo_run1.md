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
