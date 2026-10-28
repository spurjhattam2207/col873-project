# Idea B: keyed partition inside the head's top-m (HumanEval, n=1, temp 0.2)

Head: 9-epoch SFT head (no RL), switch threshold 0.5, gamma 0.5, hash context h=1, dedupe on, detection on the completion only
(same convention as results/wllm_humaneval.md). Negatives: base-model samples (first of the n=5 cache) and human solutions, 164 each.
Generation: kernel col873-keyed-eval, 30 min. scripts/eval_keyed_det.py. Bootstrap 95% CI over problems.

| m | delta | pass@1 | mean z | AUROC vs model | AUROC vs human | TPR@1% FPR |
|---|---|---|---|---|---|---|
| 2 | 1.0 | 62.2 | 0.38 | 0.540 [0.51, 0.57] | 0.630 | 0.024 |
| 2 | 2.0 | 61.0 | 0.50 | 0.586 [0.55, 0.62] | 0.678 | 0.037 |
| 2 | 3.0 | 51.8 | 0.55 | 0.604 [0.57, 0.65] | 0.696 | 0.012 |
| 4 | 1.0 | 62.8 | 0.14 | 0.525 [0.49, 0.56] | 0.589 | 0.018 |
| 4 | 2.0 | 56.7 | 0.33 | 0.588 [0.55, 0.63] | 0.664 | 0.037 |
| 4 | 3.0 | 49.4 | 0.40 | 0.610 [0.57, 0.64] | 0.697 | 0.012 |
| 8 | 1.0 | 63.4 | 0.47 | 0.546 [0.51, 0.58] | 0.643 | 0.012 |
| 8 | 2.0 | 56.7 | 0.59 | 0.588 [0.55, 0.63] | 0.686 | 0.024 |
| 8 | 3.0 | 53.0 | 0.65 | 0.609 [0.57, 0.65] | 0.709 | 0.024 |
| 16 | 1.0 | 61.0 | 0.70 | 0.560 [0.53, 0.59] | 0.539 | 0.012 |
| 16 | 2.0 | 54.3 | 0.83 | 0.595 [0.55, 0.64] | 0.575 | 0.030 |
| 16 | 3.0 | 47.0 | 0.90 | 0.621 [0.57, 0.67] | 0.602 | 0.037 |

For reference (results/wllm_humaneval.md, KGW on the full vocabulary, n=5): delta 1/2/3 gives pass@1 64.0/58.2/49.7 and
AUROC vs model 0.595/0.703/0.836. CodeTracer-lite runs 1 and 2: AUROC 0.50 and 0.52 at unchanged pass@1.

Result. The keyed split is calibrated (results/keyed_audit.md: 0 false positives at z > 4) and beats the
RL baseline's detection (0.54 to 0.62 against 0.50 to 0.52), but it is far weaker than plain KGW at the same pass@1:
at pass@1 around 50, KGW reaches AUROC 0.84 and B reaches about 0.61. Mean z never exceeds 0.9, so nothing
approaches the z > 4 threshold. Pass@1 falls with delta about as fast as KGW's, so the damage is paid without the signal.
Cause (hypothesis, tested next): the switch fires on few positions (about 14 scored tokens per text) and the bias
only acts when the head's top-m holds more than one plausible token, so each scored token carries little evidence.
Next check is the plan's switch-off ablation (threshold lowered), results below once run.
