# GRPO run 2: contrastive reward (OpenCoder-1.5B, MBPP-train, 250 steps)

Same setup as run 1 (results/grpo_run1.md) except the z term: for each prompt, 4 unbiased rollouts
(delta 0) are scored by the current head and the reward is pass + clip((z - mean z_ref)/4, -1, 1).
Wall time 143 min. Four extra rollouts per prompt raised generation from 19 to 27 s per step.

| steps | pass | z (watermarked) | z_ref (unbiased) | excess | scored tokens T |
|---|---|---|---|---|---|
| 1-25 | 0.47 | 2.32 | 2.23 | 0.09 | 7.9 |
| 51-75 | 0.47 | 3.07 | 2.89 | 0.18 | 13.8 |
| 101-125 | 0.59 | 3.03 | 2.75 | 0.28 | 12.6 |
| 151-175 | 0.47 | 4.47 | 4.23 | 0.24 | 28.7 |
| 201-225 | 0.46 | 4.82 | 4.41 | 0.42 | 33.3 |
| 226-250 | 0.54 | 4.70 | 4.42 | 0.28 | 30.3 |

The excess over unbiased text stays between 0.1 and 0.5 while z_ref itself drifts from 2.2 to 4.4:
the head still learns to flag code in general (T rises 4x), the contrast only removes part of it.

## Held-out results (kernel col873-head-eval, scripts/eval_head_det.py, scripts/audit_head.py)

| benchmark | pass@1 wm / base | AUROC vs model negatives | AUROC vs human | mean z wm / model / human | FPR at z>4 on human |
|---|---|---|---|---|---|
| HumanEval | 66.7 / 66.6 | 0.520 [0.507, 0.536] | 0.530 | 9.76 / 9.25 / 9.12 | 1.00 |
| MBPP-test | 56.9 / 55.5 | 0.515 [0.502, 0.528] | 0.452 | 4.50 / 4.52 / 4.73 | 0.61 |

Read: a small but real gain over run 1 (0.498 and 0.502), still far from the paper's 0.78. The
detector is as miscalibrated as before (100% FPR on HumanEval human code at z > 4). TPR at 1% FPR is
0.055 on HumanEval and 0.006 on MBPP.

Likely reasons (not all tested): green list is half the vocabulary, and the head's top half already
contains the LM's tokens, so delta 2 cannot move the sampling distribution much; 250 steps of 32
rollouts is about 1/60 of the paper's rollout count per step budget; single seed; unweighted z term
(clip at 4) rewards T growth. What we did not test: larger delta in training, a smaller green fraction,
a much longer run. Gate of 25 Oct applies: the RL baseline is frozen here and reported as it is.

## Correction (28 Oct): completion-only scoring

HumanEval rows above included the prompt. Completion-only: AUROC vs model negatives 0.534 [0.510, 0.559], vs human 0.530;
mean z of human solutions 4.52 and a false positive rate of 0.65 at z > 4 (base-model samples 0.59). MBPP rows are unchanged.
