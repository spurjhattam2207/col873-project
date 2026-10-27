# Keyed partition: calibration on text that never used the key

Head: SFT head (9 epochs), switch threshold 0.5, gamma 0.5, key hash context h=1, n-gram dedupe on.
scripts/audit_keyed.py, scripts/audit_keyed_keys.py. Texts: human solutions and one base-model
sample per problem; texts with fewer than 5 scored tokens are left out of the z statistics.

| set | m | texts | mean z | sd | frac z > 4 | green fraction | scored tokens per text |
|---|---|---|---|---|---|---|---|
| HumanEval human | 16 | 161 | -0.01 | 0.80 | 0 | 0.497 | 13.8 |
| HumanEval model | 16 | 160 | -0.15 | 0.88 | 0 | 0.479 | 14.1 |
| MBPP human | 16 | 131 | 0.64 | 0.85 | 0 | 0.606 | 3.2 |
| MBPP model | 16 | 222 | 0.27 | 0.87 | 0 | 0.578 | 4.4 |

(m = 4 and 64 give the same picture, see results/raw/audit_keyed.log.)

Compare with the CodeTracer-style head as a detector (results/grpo_run1.md): mean z 9.6 and a
100% false positive rate at z > 4 on the same HumanEval solutions. The keyed split gives zero
false positives at z > 4 on all four sets.

Caveat found while checking the MBPP green fraction of 0.58 to 0.61: over 8 different keys the
pooled green fraction on MBPP human code ranges from 0.31 to 0.70 (mean z from -0.93 to +0.94,
still no z > 4). Cause: MBPP solutions are short (3 scored tokens per text) and a few very common
(context, token) pairs such as a newline after a colon appear in almost every text, so whether
those pairs are green under a given key shifts every text the same way. The per-position coin is
fair over keys, but across documents the positions are not independent. Dedupe only removes repeats
inside one text. Consequences: (1) report the key-averaged null, not one key; (2) the threshold
should be set from a null set for the chosen key; (3) a longer hash context (h=2) spreads the
pairs out and is a cheap thing to ablate.
