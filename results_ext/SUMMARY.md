# Extension experiments: summary

Branch `extensions`. Everything new is in `ext/` (code, tests) and `results_ext/` (tables, figures, raw). Nothing under `results/`, `configs/`,
`src/`, `scripts/` or `main.tex` was touched. Commands for every table and figure: `MANIFEST_EXT.md`. Report-ready text: `DRAFT_PARAGRAPHS.md`.
Scoring conventions are the report's (completion-only body, first position skipped, distinct (context, token) pairs, floors 20 and 5, AUROC vs human,
human FPR at z > 4 next to every detection number, bootstrap over problems with 1000 resamples and seed 0, paired where comparing).

Reproduction check: the plain z computed by `ext/` equals the stored z of the report exactly (max absolute difference 0.0 on all 328 stored samples, identity and combo, KGW d3).

## What changed vs the report

(filled in as steps finish; see the sections below)

## Run log

* 28 Nov 13:3x IST: branch created; C1 (Qwen chat) and the M1/M4 forward-pass kernel pushed to Kaggle; C2 run on CPU while the kernels queued.

---

## C2: held-out mechanical attacks for selection (status: done)

Table: `c2_heldout.md` (floors 20 and 5, paired differences, applicability and pass rate). Code: `ext/attacks2.py`, `ext/c2_prep.py`, `ext/c2_eval.py`.

Attacks never used at selection time: yapf (pep8 style, replaces black), rename of locals to random English words (own seed), swap of adjacent independent pure
assignments (AST def-use check), three unused assignments inserted into the entry function. All 10 samples per problem for KGW d1, d2, d3 and KGW-norm d3, plus the human solutions.

* Correctness: attacked pass rate equals the clean pass rate in every cell (0 pass-to-fail flips, 0 fail-to-pass, on 6560 attacked programs and 164 human ones).
* Applicability: yapf 0.1 to 1.8% of model programs unchanged (49% of human ones, already pep8); rename_w could not apply to 24 to 38% (no local assignment to rename); unused 3 to 18%;
  **swap applied to only 8% of programs** (91.6 to 92.6% had no provably safe adjacent pair), so the swap column is close to a no-op and says little.
* Selection generalises across these mechanical edits. Floor 20, robust pick minus unselected, paired AUROC difference: KGW d1 yapf +0.074 [+0.049, +0.098], rename_w +0.073 [+0.039, +0.108];
  KGW d3 yapf +0.084 [+0.060, +0.111], rename_w +0.090 [+0.065, +0.118]; KGW-norm struct d3 yapf +0.093 [+0.070, +0.117], rename_w +0.091 [+0.069, +0.115]. The gain is about the same size as on clean text (+0.074 to +0.092),
  so the selected samples are not merely tuned to the three attacks used in selection. Quality+robust keeps about half of that gain (+0.03 to +0.06) for a pass@1 close to the unselected value (e.g. KGW d3: 53.0 vs 49.6 unselected, 47.6 robust).
* Retention of the robust pick under yapf and rename_w is 0.82 to 0.89 for KGW (0.96 to 1.07 for KGW-norm struct), against 0.72 to 0.82 for the unselected pool; the intervals overlap, so retention itself is not clearly improved, only the level.
* `unused` does not hurt detection: it adds a few repeated pairs, and retention is about 1 (above 1 for several unselected cells at floor 20 because short samples cross the floor).
* Human FPR at z > 4 is 0.0% in every cell (unattacked human code).

Interpretation: against purely mechanical edits (formatter, renaming, dead code) the selection gain survives unchanged; the failure of selection on rewriting (paraphrase) is therefore a property of rewriting, not of selection overfitting to its three simulated attacks. Caveat: held-out here means unseen edits of the same kind (token-level surface changes), and swap is nearly vacuous on short HumanEval functions.

---

## M2: author-level pooled detection (status: done; run before M1 finished because it needs no GPU, M1 is still waiting on forward passes)

Tables: `m2_pooled.md` (both floors, N in 1,2,5,10,20,50,100), `m2_pooled.json`; figure `fig_m2_pooled.png`. Code: `ext/pool.py` (N=1 equals the per-function z, tested), `ext/m2.py`.
EWD pooling is not included yet (depends on M1). Human FPR at z > 4 is 0.0% at every N and condition (floor 20), for the human sets of the same N problems.

* Clean and combo, KGW d1, d2, d3, KGW-norm struct d3, and their best-of-10 robust / quality+robust picks: pooled AUROC reaches 1.00 by N = 20 (d2, d3, picks) to N = 100 (unselected d1 under combo: 0.57 at N=1, 0.79 at N=20, 1.00 at N=100).
  TPR at the 1% FPR threshold is 1.00 at N = 100 everywhere except unselected KGW d1 / d2 under combo (0.93 / 0.99).
* The Gaussian prediction Phi(sqrt(N) Phi^-1(AUROC_1)) matches KGW within about 0.03 at every N (e.g. d3 clean N=5: 0.96 observed vs 0.93). KGW-norm struct is better than predicted (N=5: 0.84 vs 0.69; N=20: 0.96 vs 0.84): its single-function AUROC is depressed by many z = 0 floor cases that vanish once functions are pooled.
* Paraphrase A (prompt A, in-sample for the selection): KGW d3 with 5 unselected samples 0.79 at N=20 and 0.98 at N=100 (TPR at 1% FPR 80%); robust5 pick 0.82 and 1.00 (TPR 94%); KGW-norm struct d3 robust5 pick 0.85 and 1.00 (TPR 96%). KGW d2 unselected one sample: 0.61 at N=100, TPR 3%.
* Paraphrase B (held out, prompt B, temperature 0.7): **no detection for KGW d3**: unselected first sample 0.55 and robust5 pick 0.74 at N=100, both inside the chance band ([0.03, 0.81] and [0.05, 0.97]). KGW-norm struct d3 para5 pick (selected on prompt-A paraphrase) is the exception: 0.79 at N=20 (inside the band [0.29, 0.71] upper edge 0.71, just outside) and 0.98 at N=100 (band [0.05, 0.93]), TPR 66%; its robust5 pick 0.79 at N=100 is inside the band.
* Chance band: with 164 problems the pooled sets overlap, so at N >= 50 a small chance difference between the two groups is resolved and AUROC wanders far from 0.5 (the permutation band widens to [0.03, 0.81] at N = 100). Paraphrase B AUROCs such as 0.36 (KGW d3 para5 pick, N=100) are inside that band and mean nothing. Only values outside the band are evidence.

Interpretation: author-level pooling turns a weak per-function signal into a reliable test within 20 functions for clean and mechanically attacked code, and within about 100 for in-sample paraphrase; against a held-out paraphrase it works only for the KGW-norm picks selected with paraphrase feedback, and only at N close to 100 (the maximum our 164 problems support), which also makes that number the least trustworthy one here (sets overlap by about 60%).

---

## M3: semantic-signature selection (status: gate FAILED, M3 stopped as pre-specified)

Table: `m3_gate.md`; code `ext/m3_gate.py`. Threshold fixed in advance: proceed only if (b) candidate-vs-own-paraphrase sign-flip rate / (a) candidate-vs-candidate rate < 0.5.
UniXcoder-base mean-pooled, L2-normalised embeddings of the entry-function body, b = 16 keyed hyperplanes, rates averaged over 20 keys, 5 candidates per problem with prompt-A paraphrases (the only paraphrases that exist for several candidates).

| cell | (a) candidate vs candidate | (b) candidate vs paraphrase | ratio |
| --- | --- | --- | --- |
| KGW d3 | 0.101 | 0.233 | 2.30 |
| KGW-norm d3 | 0.090 | 0.224 | 2.50 |

Negative result: a paraphrase moves the signature **more than twice as often** as swapping to a different sampled solution of the same problem (centered embeddings: 2.28 and 2.46, same story). Candidates of one problem are near-duplicates in embedding space (about 10% of bits differ, so a 16-bit pattern would differ in under 2 bits between candidates and there is almost nothing to select on), while the Llama rewrite changes the surface enough to flip about 23% of bits. A semantic signature that separates candidates is erased by the paraphrase that is supposed to be survived. No selection, detection or pass@1 was computed; nothing was tuned on paraphrase B.

---

## M4: quality-aware selection on the idea-A heads (status: done)

Table: `m4_heads.md` (both floors, all selections per seed, four-seed mean/sd, paired differences). Code: `ext/m4_eval.py`, `ext/prep_m4.py`; log-probs of the 6,560 head samples under the unbiased OpenCoder computed on the Apple GPU (`ext/m4_local.py`; the Kaggle kernel never left the queue). Same pipeline run for KGW d1 / d2 (it reproduces the report's Table 5 pass@1 of 61.6 for the robust pick).

Quality+robust, four seeds (200-step idea-A heads), floor 5, AUROC vs human, mean (sd over seeds): struct detector clean 0.657 (0.011), combo 0.652 (0.010), pass@1 65.2 to 67.7; all-class detector clean 0.648 (0.009), combo 0.617 (0.011), pass@1 65.2 to 67.1. KGW d1: 0.665 / 0.630, pass@1 68.3; KGW d2: 0.736 / 0.676, pass@1 63.4. Human FPR at z > 4 is 0.0% everywhere.

* Against KGW d2 the heads are clearly worse: clean -0.079 (struct) and -0.088 (all), per-seed 95% intervals exclude 0 in all four seeds; combo -0.024 / -0.058.
* Against KGW d1 the heads are level: clean -0.008 (struct, per-seed intervals all contain 0), combo +0.022 (sd 0.010 over seeds, every per-seed interval contains 0). The only cell flagged `clears seed spread` (struct vs d1, combo, floor 5) is a gain smaller than the paired bootstrap uncertainty of any single seed (about +-0.06), so we do not count it. At floor 20 the struct detector is 0.08 to 0.14 worse than KGW.
* Seed spread is small (sd 0.009 to 0.011 AUROC), much smaller than the difference to KGW d2, so the ranking is not a seed artefact.

Interpretation: quality-aware selection helps the heads about as much as it helps KGW (it was the selection that lifted them from about 0.59 unselected to 0.65), but it does not make the heads better than KGW at the same pass@1: at about 65% pass@1 KGW d1 (68.3) and d2 (63.4) bracket the heads and match or beat them. Negative result for the heads as a way to buy detection.

---

## M1: entropy-weighted detection on the existing samples (status: done; negative result)

Tables: `m1_ewd_floor20.md`, `m1_ewd_floor5.md` (plain vs EWD primary, paired differences, human FPR), `m1_variants_floor{20,5}.md` (all weight variants); figure `fig_m1_frontier.png` (pass@1 vs AUROC, KGW d1, d2, d3, clean and combo, floor 5). Code: `ext/ewd.py` (uniform weights reproduce the plain z exactly: unit test), `ext/fwd.py`, `ext/m1_eval.py`.
Primary variant fixed in advance: Shannon entropy of the generator (OpenCoder-1.5B-Instruct) on the scored code alone (no prompt). Secondary: spike entropy; proxy Salesforce/codegen-350M-mono (other family, aligned to generator tokens by character offsets: the proxy token whose span contains the first character of each generator token, entropy of the distribution that predicted that proxy token); with-prompt upper bound. Entropies were recomputed on every attacked text. Forward passes ran on the Apple GPU (fp16) because the Kaggle kernel never started.

* EWD does not beat plain z on KGW. Unselected KGW, floor 20, clean, EWD minus plain (paired 95% CI): d1 -0.008 [-0.055, +0.037], d2 -0.027 [-0.067, +0.012], d3 -0.044 [-0.082, -0.008]; combo -0.013, -0.020, -0.036 (all intervals contain 0). On the best-of-10 robust picks EWD is worse: floor 5 combo d1 -0.040 [-0.077, -0.004], d2 -0.051 [-0.089, -0.014], d3 -0.058 [-0.095, -0.021].
* KGW-norm: struct detector -0.034 clean (floor 20), +0.017 (floor 5), all intervals contain 0; the all-class detector gains +0.035 [+0.003, +0.072] clean at floor 5 (unselected) but nothing under combo (+0.029 [-0.009, +0.067]) or on the robust picks (+0.009 clean, -0.007 combo). One interval out of about 80 excludes zero in EWD's favour at floor 5: that is what chance gives.
* Paraphrase B (picks that exist, kgw d3 and knorm d3): KGW +0.017 / +0.020 (floor 20) with intervals containing 0; KGW-norm struct +0.052 [+0.007, +0.100] and +0.056 [+0.009, +0.109] at floor 20, but at floor 5 +0.023 and +0.030 with intervals containing 0, and the AUROCs stay near 0.5 (0.55). Not a usable detector.
* Spike entropy is about the same as plain (KGW d3 clean 0.747 vs 0.742). The proxy entropies are slightly worse than the generator's (0.680 vs 0.698 KGW d3 clean), so detection without the generator's weights loses a little against the already-null gain.
* With-prompt upper bound (labelled as such): KGW d3 clean 0.780 vs 0.742 plain (+0.04), d2 0.767 vs 0.691, norm:all 0.779 vs 0.705; it does not help under the combined attack (KGW d3 0.640 vs 0.638). So the code path works (alignment and weights are right) and the information that helps is the prompt, which a realistic detector does not have.
* Human FPR at z > 4: 0.0% for every weighting.
Interpretation: weighting by the entropy of the scored code alone does not help here, because HumanEval completions are short, strongly constrained and the generator's entropy on them is dominated by a few uncertain positions that the dedupe already thins; entropy-weighting also shrinks the effective sample size, which hurts the picks (their z is built on many modestly green pairs). We therefore did not add EWD to the pooling in M2.

---

## C1: Qwen2.5-Coder-1.5B-Instruct with the chat template (status: partial, quality+robust pending the log-prob kernel)

Table: `c1_qwen_chat.md`; code `ext/gen.py`, `ext/kaggle/c1/driver.py`, `ext/c1_eval.py`. Raw generations with model, key, delta, gamma, h and output vocab per record: `results_ext/raw/c1_{base,kgw_d2,kgw_d3}.jsonl.gz` (one record per problem, 5 samples). Run on Kaggle (T4 x2, fp16, one process per GPU, resumable JSONL), after about 3 h in the queue. This replaces the base-model Qwen cell flagged in review. Chat template with the assistant turn prefilled with a code fence plus the problem prompt (same stop words, completion-only scoring); output vocabulary 151936.

* pass@1: unwatermarked 67.9, KGW d2 61.7, KGW d3 52.0. Syntax error rate 0.1%, 0.0%, 0.7% (the earlier raw-prompt harness gave 11 to 14% pass@1 with this model, so the chat template fixes the deviation).
* Floor 20, unselected AUROC vs human: d2 clean 0.660 [0.615, 0.708], combo 0.529 [0.479, 0.579]; d3 clean 0.748 [0.704, 0.791], combo 0.601 [0.551, 0.650]. Floor 5: d2 0.668 / 0.540, d3 0.759 / 0.613. Human FPR at z > 4: 0.0%.
* Best-of-5 robust pick vs unselected (paired, floor 20): d2 clean +0.048 [+0.028, +0.069], combo +0.104 [+0.083, +0.126], pass@1 61.7 to 58.5; d3 clean +0.040 [+0.017, +0.065], combo +0.105 [+0.088, +0.125], pass@1 52.0 to 49.4. The selection gain therefore replicates on a second model family, with a combo gain comparable to OpenCoder's (+0.12 at k = 10).

---

## Follow-ups (second round)

### M2 null check and units (status: done; changes how far we quote N)

`m2_pooled.md` now has, per N, the mean and sd of the pooled z of the human sets, the share above 4, and the median pooled token count and distinct scored pairs of the watermarked sets.

* **The pooled human z drifts from N(0,1), downward.** Unselected KGW (floor 20, clean), mean pooled human z: -0.08 (N=1), -0.13 (2), -0.41 (5), -0.61 (10), -0.90 (20), -1.06 (50), -1.09 (100); KGW-norm struct d3: -0.09, -0.42 (2), -0.79 (5), -1.07 (10), -1.24 (20), -1.59 (100). Combo is similar (-1.37 at N=100). Paraphrased human code drifts slightly upward (+0.3 at N=100). The cause is a fixed-key effect: the frequent (context, token) pairs of human code, which the pooled dedupe counts once, happen to be slightly more red than green under this key (green fraction 0.488 over 2,202 distinct pairs at N=100), and pooling shrinks the noise but not this offset. The sd over draws (0.5 to 0.8) is below 1 because draws overlap heavily, so it understates the real between-author spread and is not evidence of calibration.
* Consequences: human FPR at z > 4 stays 0.0% at every N (the drift is conservative for false accusations), and TPR at 1% FPR uses the empirical human threshold so it stays valid. But AUROC against human sets at large N is partly a human-set-shifted-negative effect, and a z > 4 rule at N >= 20 is more lenient to the author than a calibrated one would be. **We cap the quoted N at 5 for KGW and 2 for KGW-norm struct (|mean| <= 0.5 in sd units of the single-function z) when making calibrated-z claims; larger N are shown as empirical AUROC / TPR against human sets only.** A per-key empirical null (resampling human sets for the actual key) is the correct detector at large N.
* Units, clean unselected KGW d3: median 233 tokens / 159 distinct pairs at N=5; 1,002 / 564 at N=20; 2,537 / 1,234 at N=50; 5,119 / 2,178 at N=100 (KGW-norm struct keeps only about 0.3 distinct pairs per token: 393 at N=100). Best-of-10 picks are slightly longer (6,195 tokens / 2,521 pairs at N=100). Under in-sample paraphrase (prompt A, KGW d3, 5 samples) N=100 is 6,701 tokens / 2,892 pairs (AUROC 0.98, TPR 80%); under held-out prompt B (6,292 tokens / 2,978 pairs) KGW d3 is not detected.

### M1 reconciliation with the released EWD code (status: done)

Read `watermark.py` of github.com/luyijian3/EWD. Their detector (`type == 'ewd'`): (1) feeds the **whole tokenised text including the prompt** to the model, computes the **spike entropy** sum_k p_k / (1 + z p_k) at every position and then drops the prefix entries (`entropy[len(tokenized_prefix):]`), so the prompt is in context; (2) subtracts the **minimum** spike entropy of the scored positions (`SE = entropy - min(entropy)`); (3) scores **every** position, with repeated n-grams not deduplicated (`ignore_repeated_bigrams` raises NotImplementedError); (4) the z numerator sums the weights of green tokens and the denominator uses the sum of squared weights over all positions. Our primary variant differed in all of these: Shannon entropy, no prompt, no shift, deduplicated pairs. We therefore added their variant (spike, min-shifted, prompt in context) and the no-prompt min-shifted one: `m1_released_style.md`, `m1_variants_floor*.md`.
Result: with the prompt in context and their weighting, EWD does help on clean text. Floor 20, released-style minus plain, paired 95% CI: KGW d1 +0.054 [+0.012, +0.097], d2 +0.078 [+0.040, +0.116], d3 +0.038 [+0.003, +0.074]; KGW-norm all +0.078 [+0.043, +0.116]; KGW-norm struct +0.002. Under the combined attack the gain is +0.008 to +0.036 with most intervals containing zero (KGW-norm all +0.036 [+0.002, +0.074]). Without the prompt the same weighting gives -0.008 to +0.00 (KGW d2 0.694 vs 0.691 plain), i.e. nothing. So our negative result is for the realistic prompt-free detector; the published gain needs the prompt (or an equivalent) at detection, which is exactly what is unavailable once a function is copied out of its context. Human FPR 0.0% in all cells.

### Raw files (status: done)
The branch was not pushed, so history was rewritten (`filter-branch` over the 9 branch commits) and the 47 MB `m1_gen.jsonl`, `m1_proxy.jsonl` and the uncompressed C1 jsonl no longer appear in any commit; the `.jsonl.gz` versions are tracked and the uncompressed copies are git-ignored.

## Review round (29 Nov): text fixes, key-permutation null, Figure 3

**M2 null across keys** (`ext/m2_keys.py`, `results_ext/m2_keys.md`; KGW, clean, floor 20, 300 draws per N, 200 random keys, N = 5, 20, 100).
- Human pooled z across keys is calibrated: mean -0.01 to -0.04, SD 0.96 to 1.00, 0 of 60,000 scores above 4 at every N. The fixed-key drift (mean -0.9 at N=20 under the default key) is a property of the default key: a per-set mean over keys stays within +-0.12.
- Fixed-key human FPR = 0 is therefore not key luck (random keys also give 0/60,000). But the default key lowers the human scores, which flatters AUROC: against the human z under random keys the same watermarked sets reach 0.73 / 0.95 / 1.00 at N=20 (KGW d1 / d2 / d3 unselected) instead of 0.93 / 0.99 / 1.00 (same-key human sets); 0.95 / 1.00 / 1.00 at N=100.
- Key-permutation test (p <= 0.01 over 200 keys, min p 1/201): TPR unselected d1 / d2 / d3 = 2 / 11 / 45% at N=5, 8 / 42 / 93% at N=20, 25 / 100 / 100% at N=100; best-of-10 robust d1 / d3 = 6 / 71% (N=5), 19 / 100% (N=20), 94 / 100% (N=100). Human FPR under the same rule 0%.
- Negative control (unwatermarked OpenCoder samples vs human): AUROC 0.61 / 0.70 / 0.85 (N=5/20/100) under the default key, 0.46 / 0.42 / 0.44 against the random-key human null, at most 0.7% of sets reach p <= 0.01. The default-key AUROC > 0.5 is the key's treatment of human code, not detection of model text; 5.5% / 7.0% / 14% of wrong keys reach that AUROC.
- Not done: KGW-norm (its hash differs), attacked text, paraphrased text.

**Text fixes** in `report/main_ext.tex`: abstract (about 220 words, no "dead code", pooled numbers = 5.5), paraphrase-B wording ("not detected within our 164 problems; underpowered at N=100", with the chance bands), paraphrase-A 0.976 (5 samples) lies above the upper edge of its band [0.03, 0.82]; the one-sample 0.985 sits on the edge [0.02, 0.98]; Kirchenbauer comparison (800 tokens at FPR 1e-5 after human paraphrase of prose, not comparable); Xu et al. linked to the CodeTracer-style head result (Section 5.8); Section 3 model list, "(base)" marks, floor for Qwen numbers; broken 5.4 sentence; "Five checks"; "Most cells use one seed"; conclusion wording.

**Figure 3** (`ext/m2.py::figure`, `ext/m2_fig.py`): 2x2 panels, at most 5 series each, grey chance band in the paraphrase panels (mean of the series' own bands, which differ by < 0.1), Gaussian-prediction lines dropped.

**Page budget**: body ends on page 8 again. Cut to fit: Figure 1 (pass@1 vs AUROC for every method; Table 1 has the numbers), the RL-heads table (numbers are in the 5.8 prose), the per-point-of-pass@1 sentence in 5.3, two lines of "Smaller negatives", MBPP subsection shortened, frontier figure narrowed (0.85 to 0.62 text width), Limitations tightened; Idea C reduced to one sentence.

**Qwen download**: the huggingface.co route ran at 0.17 MB/s; hf-mirror.com gave 2.3 MB/s on a ranged request and about 0.8 MB/s sustained via `curl -C -` into `/private/tmp/qwen_inst`; `QWEN_DIR=/private/tmp/qwen_inst python -m ext.c1_lp` runs the log-prob pass when the file is complete (a waiter starts it automatically). The Kaggle kernel `col873-ext-c1lp` stayed QUEUED.

**C1 quality+robust (done 29 Nov, Kaggle kernel col873-ext-c1lp completed; local download stopped)**: Qwen2.5-Coder-1.5B-Instruct, floor 20, vs unselected: combined AUROC +0.048 [+0.034, +0.065] (d2) and +0.062 [+0.045, +0.081] (d3); clean AUROC +0.010 [-0.006, +0.027] and +0.006 [-0.013, +0.022]; pass@1 62.8 vs 61.7 (d2) and 56.1 vs 52.0 (d3), no paired interval computed. Table: `results_ext/c1_qwen_chat.md`; raw: `results_ext/raw/c1_lp.jsonl.gz`.

## Round 3 (29 Nov, after the literature search): four items, integrated in `report/main_ext2.tex` (main.tex and main_ext.tex untouched; tag `submission-ext-v1` marks the state before this round)

1. **Model-aware detector (control variate)** `ext/cv_fwd.py` (Apple GPU, 43 min, 4,343 texts, top-64 next-token probabilities with and without the function header), `ext/cv_eval.py`, `ext/cv_select.py`; tables `cv_detect_perfn.md`, `cv_detect_pooled.md`, `cv_select.md`.
   z_cv = sum(x - G) / sqrt(sum G(1-G)), G = generator's green mass at the position. Valid under a key-permutation null for any G (E_key[x - G] = 0 for text not made with the key).
   - Per function, floor 20, with header: clean AUROC +0.116 [+0.060, +0.169], +0.124 [+0.077, +0.173], +0.076 [+0.035, +0.118] (d1, d2, d3); without header +0.03 to +0.04 (CIs include 0). Human FPR z>4 0%. Unwatermarked control 0.554 -> 0.518.
   - Combined attack: no gain (-0.03 to +0.02). Picks made by z_cv: combo level with plain picks (+0.003 to +0.016), clean +0.04 to +0.10.
   - Pooled, 100-key permutation, p <= 0.01: KGW d1 unselected detected in 80.5% of N=20 sets (plain 3.5%), 38.5% at N=5 (plain 3.5%); d2 88% vs 14% at N=5. Human sets flagged 0 to 0.5%, unwatermarked 0%. Human z_cv SD over keys 1.1 to 1.3: use permutation p-values, not z > 4.
   - Not done: paraphrase sets, proxy model.
2. **Selection without a bias** `ext/sel0.py`, `sel0.md`: robust pick on 10 unwatermarked samples, k=10, floor 20: pass@1 65.2, clean 0.634, combo 0.660. vs KGW d1 unselected: pass@1 -1.1 [-5.1, +3.2], clean +0.008 [-0.022, +0.037], combo +0.074 [+0.051, +0.099]. KGW d1 robust pick is +0.076 clean / +0.039 combo above it for 3.7 points of pass@1 (CI includes 0).
3. **Related work** verified on the arXiv API: WaterMax 2403.04808, WaterSearch 2512.00837, Verma et al. 2506.04462, Fernandez et al. 2512.16904 (post-hoc, code hardest), Waterfall 2407.04411, RoCoMark 2611.11399 (AUROC 0.742 after LLM rewriting, abstract), Unigram 2306.17439, Suresh et al. 2403.17983, Three Bricks 2308.00113, SemStamp 2310.03991. Bib in `report/refs_ext2.bib`.
   Unigram gate (scratch script, not kept): after paraphrase A, 64% of distinct token types survive (71% without identifiers) vs 44-48% of KGW pairs on the same rows; below the 75% gate, so no regeneration.
4. **Exact binomial p** `ext/exact_p.py`, `exact_p.md`: AUROC by -log p within +0.013 of z; human FPR at the z=4-equivalent level 0% either way; z-test level on human code 1.8-3.7% at nominal 5% vs 0.6-1.8% exact.

Page budget for main_ext2.tex (body still ends on page 8; refs + appendix now run to page 10): cut the key-variance table (numbers moved to prose), the MBPP subsection (one sentence kept), the frontier figure (numbers in prose), shortened the RL, EWD, signature, counting and 5.5 key-null paragraphs, conclusion rewritten shorter.

## Round 4 (29 Nov, final edits to main_ext2.tex)
- Paraphrase key-permutation test (`ext/para_keys.py`, `para_keys.md`; KGW d3, 200 keys, 300 draws, p <= 0.01): prompt A detects 35% (first sample) and 63% (robust pick) of N=100 sets, 8% at N=20; paraphrased human sets flagged 0 to 1%. Prompt B (held out): 0 to 1.7% at N=20 and N=100, human 0%. Replaces the label-exchange band claim in 5.5.
- Pooled model-aware rerun harmonised with 5.5 (`cv_detect_pooled.md` now 200 keys, 300 draws): plain detection at N=20 6 / 45 / 95% (d1 / d2 / d3), AUROC vs random-key human null 0.73 / 0.95 / 1.00; z_cv with header 89% (d1, N=20), 41% vs 1% (d1, N=5), 91% vs 14% (d2, N=5); no human or unwatermarked set flagged. Human z_cv SD over keys 1.1 to 1.35.
- Text: one rule for the header (benchmark prompt, used by EWD-with-header +0.078 and z_cv +0.124 at d2; needs the generator's weights, like SWEET; combo strips the docstring), abstract quotes the key-null pooled numbers, Figure 1 caption states the unwatermarked 0.61 to 0.87 (default key) and 0.41 to 0.49 (key null), "not key luck" reworded, per-function unwatermarked baseline 0.554 in Section 3, intro and contribution (2) updated, Zhao et al. attribution fixed, Fernandez et al. bib to ICML 2026 (PMLR 306), RoCoMark 0.742 checked in the paper body (average over five LLM rewriting attacks; HumanEval and MBPP among the benchmarks), spacing and SemStamp sentence fixed.
- Further cuts to stay on 8 body pages: two sentences of 5.3, the B switch-threshold detail in 4.3, the paraphrase analysis paragraph condensed, "Smaller negatives" and the learned-head selection paragraph shortened, the Kirchenbauer comparison shortened.
