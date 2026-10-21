# WLLM (green/red, Kirchenbauer et al. 2023) on HumanEval, OpenCoder-1.5B-Instruct

Own implementation (src/kgw.py), gamma 0.5, context 1 token, keyed hash, n=2
samples per problem, temperature 0.2. Detection re-encodes the generated text
and counts green tokens with n-gram dedupe; samples under 20 scored tokens are
dropped ("scored" column, short completions have no usable z at all).
Unwatermarked pass@1 is 66.6 (n=5, results/base_opencoder.md).

Negatives: unwatermarked OpenCoder generations (653 of 820 scorable) and canonical
human solutions (134 of 164). Bootstrap 95% CI over samples, 500 resamples.

| delta | negatives | pass@1 | scored | mean z | AUROC [95% CI] | TPR@1%FPR | TPR@5%FPR | frac z>4 |
|---|---|---|---|---|---|---|---|---|
| 1 | model | 64.0 | 0.79 | 0.29 | 0.595 [0.556, 0.634] | 0.019 | 0.097 | 0.000 |
| 1 | human | 64.0 | 0.79 | 0.29 | 0.629 [0.575, 0.686] | 0.089 | 0.143 | 0.000 |
| 2 | model | 58.2 | 0.70 | 0.69 | 0.703 [0.664, 0.739] | 0.052 | 0.205 | 0.000 |
| 2 | human | 58.2 | 0.70 | 0.69 | 0.737 [0.686, 0.785] | 0.175 | 0.293 | 0.000 |
| 3 | model | 49.7 | 0.68 | 1.52 | 0.836 [0.804, 0.864] | 0.234 | 0.482 | 0.041 |
| 3 | human | 49.7 | 0.68 | 1.52 | 0.863 [0.823, 0.902] | 0.432 | 0.563 | 0.041 |

Reading it:
- The trade is steep. Each unit of delta buys roughly 0.12 AUROC and costs 6 to 8
  points of pass@1. At delta 3 only 4% of samples cross z=4.
- Code completions are short (about 65 tokens on average) and most positions are
  near-deterministic, so there are few tokens where the bias can act. That is the
  low-entropy problem the task description names, here measured.
- Human negatives are easier than model negatives at every delta. The model's own
  samples are slightly more "green-leaning" under the hash than canonical code,
  probably from repeated n-grams the dedupe doesn't remove fully (different
  contexts, same token).
- Baseline to beat: the CodeTracer paper reports AUROC 77.7 at pass@1 62.65 on
  OpenCoder. In our sweep nothing sits there yet: delta 2 gives 0.70 at 58.2, delta 3
  gives 0.84 at 49.7.
- Caveat on the pass@1 column: n=2 here against n=5 for the base number, so
  differences of a point or two are inside sampling noise. Not yet a paired test.

Raw: results/raw/wllm_humaneval.json (not committed). Code: scripts/wllm_eval.py.
