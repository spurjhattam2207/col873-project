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
