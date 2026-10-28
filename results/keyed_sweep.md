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

## Switch ablation (kernel col873-keyed-eval v2, 12 min; thr -1 means the switch is ignored, every position eligible)

| m | delta | switch thr | pass@1 | mean z | AUROC vs model | AUROC vs human | TPR@1% FPR |
|---|---|---|---|---|---|---|---|
| 8 | 2.0 | -1.0 | 55.5 | 0.43 | 0.585 [0.55, 0.63] | 0.677 | 0.018 |
| 64 | 2.0 | -1.0 | 54.9 | 0.69 | 0.661 [0.62, 0.71] | 0.714 | 0.030 |
| 1024 | 2.0 | -1.0 | 59.1 | 0.80 | 0.678 [0.64, 0.72] | 0.722 | 0.079 |
| 8 | 2.0 | 0.2 | 57.3 | 0.47 | 0.581 [0.54, 0.62] | 0.660 | 0.018 |
| 64 | 2.0 | 0.2 | 55.5 | 0.73 | 0.650 [0.61, 0.70] | 0.639 | 0.067 |
| 64 | 3.0 | -1.0 | 50.0 | 0.99 | 0.723 [0.68, 0.77] | 0.775 | 0.049 |

Read: the switch costs power. Ignoring it and widening the candidate set raises AUROC from 0.59 to 0.66 (m 64) and 0.68
(m 1024) at delta 2 without more damage to pass@1 than before. At m 1024, delta 2: pass@1 59.1, AUROC 0.68, against KGW's
58.2 and 0.70 at the same delta. So with enough candidates the keyed partition lands on the KGW curve; it does not beat it.
Delta 3 with m 64 and no switch gives AUROC 0.72 at pass@1 50.0 (KGW: 0.84 at 49.7). Single run per cell, n=1, so the pass@1
differences of a few points between cells are inside the noise (a binomial sd of about 3.8 points at 164 problems).

Conclusion for idea B as a detector-power method on HumanEval: calibrated and better than the RL baseline (0.50 to 0.53) but not
better than KGW. Where it could still pay is edit robustness, since the learned candidate set and the normalised seed (B-norm)
are meant to survive reformatting and renaming; that is the attack suite next.
