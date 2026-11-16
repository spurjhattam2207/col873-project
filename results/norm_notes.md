# Normalised seeding: lexer and context notes (15 Nov)

`src/norm.py` lexes with pygments and maps units to norm values (keyword, operator and punctuation text; `ID`, `NUM`, `STR`; comments, docstrings and whitespace dropped). Two departures from the plan's table, both found by testing:

- **Builtins.** A local variable named like a builtin (`sum = 0`) is a builtin token before renaming and an ordinary name after, so it would change the context. A builtin stays literal only when it is called (next token is `(`), otherwise it is `ID`. Calls to builtins are never renamed, so this is invariant.
- **Strings.** Pygments splits a string into quote and content tokens, and `ruff format` joins implicit concatenation (`'x' "y"` becomes `"xy"`). All consecutive string tokens are one `STR` unit.

**Invariance of unit sequences on real code** (entry-function bodies from the cached HumanEval runs, same sample before and after the attack):

| set | black | ruff | strip | rename | combo |
| --- | --- | --- | --- | --- | --- |
| human, 164 | 150 | 150 | 164 | 164 | 151 |
| KGW delta 2, 283 parsed | 266 | 268 | 283 | 283 | 270 |
| base, 314 parsed | 300 | 300 | 314 | 314 | 308 |

`strip` and `rename` are exactly invariant. Black and ruff change 5 to 9%: they delete redundant parentheses (15 of the 22 differences in the human set), add trailing commas when they split a line, and remove a semicolon. Skipping `( ) , ;` when building the context (they are still scored) makes black, ruff and combo 100% invariant on all three sets. That is the default (`CTX_SKIP`); `skip=()` gives the plain version for the ablation. Cost: the context no longer sees call parentheses, so `f(x)` and `f x` look alike to it.

What this does not show: invariance of the *unit sequence* is not yet invariance of the *LM token pairs* that get scored. Tokenisation can still shift after black (the plan's pair survival), which is measured next.

## Gate G0 checks (16 Nov, `scripts/norm_checks.py`, `tests/test_norm.py`)

Two design points beyond the lexer:

- **Whitespace groups.** The plan drops a unit that ends exactly at c because the next token might extend it. Most BPE tokens begin with a space and cannot extend anything, so a token with leading whitespace sees the last unit as closed; only the others drop it. Without this the previous keyword would be hidden from the context almost every time. The green mask is built per group (`NormVocab.green_mask`).
- **Green draw.** One uniform per token class from a splitmix64 hash of (key, context), vectorised over the vocabulary and also computable for a single class; the two agree exactly (tested). Whitespace-only classes are never green.

| check | result |
| --- | --- |
| generation vs detection context agreement (lexing `text[:c]` vs the whole text), eligible positions | 6449/6450 on KGW delta 2 samples, 6307/6307 on base samples (plan threshold: above 95%) |
| processor mask vs detector draw, token by token on a generated sample | all agree (unit test) |
| detector (green, n) unchanged by strip and rename on hand-written functions | yes (unit test) |
| null z on human solutions, 5 keys (15485863, 1 to 4), completion-only, under 20 pairs gives z = 0 | mean z between -0.26 and +0.35 in every cell; largest z seen 3.84 (MBPP, h=2, struct) |

Null detail, struct scoring, h=1: HumanEval mean z per key -0.10, -0.10, +0.04, -0.09, -0.08, max 2.56; MBPP +0.06, -0.18, +0.04, -0.06, -0.01, max 2.34. With h=2 the largest values are 2.98 and 3.84, closer to the z = 4 line than h=1, which is a reason to prefer h=1. The sd is 0.5 to 0.6 only because most samples are zeros (below).

**The problem.** With structural-only scoring, the share of human solutions with fewer than 20 distinct scored (context, class) pairs is 0.69 (HumanEval) and 0.73 (MBPP) at h=1 (0.64 and 0.68 at h=2). With `all` it is 0.29 and 0.14. Structural tokens repeat a lot in short code, and each (context, class) pair counts once. Under the z = 0 convention two thirds of samples would be undetectable, which could erase the robustness gain. Not decided yet. Options to test with real watermarked samples (K0 and K1 will show it): score `all` tokens; lower the 20-pair floor for the norm detectors only (and report the false-positive rate at that floor); or only report detection on samples above the floor next to the primary number.

## Pair survival (`results/pair_survival.md`)

Share of clean scored pairs still scored after the attack, HumanEval, pooled over parsed samples:

| source | detector | black | ruff | strip | rename | combo |
| --- | --- | --- | --- | --- | --- | --- |
| human | KGW (previous LM token) | 0.891 | 0.891 | 0.999 | 0.711 | 0.626 |
| human | norm h=1 struct | 0.953 | 0.953 | 1.000 | 0.997 | 0.951 |
| human | norm h=1 all | 0.937 | 0.937 | 1.000 | 0.783 | 0.727 |
| KGW delta 2 samples | KGW (previous LM token) | 0.898 | 0.898 | 0.942 | 0.779 | 0.635 |
| KGW delta 2 samples | norm h=1 struct | 0.963 | 0.963 | 1.000 | 0.996 | 0.963 |

- The norm contexts make strip and rename lossless and leave 95 to 99% of pairs after black. Scoring identifier, number and string tokens (`all`) gives rename back: their classes are the token text, which a rename changes.
- Unexplained: KGW loses 22 to 29% of its pairs under rename yet its AUROC retention under rename was about 1.0 (`robustness_existing_notes.md`). So pair survival alone does not predict retention for KGW; the lost pairs seem to carry little of the signal. I have not tested why.
