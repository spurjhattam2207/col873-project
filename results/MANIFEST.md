# Results manifest

Every table and figure with the command that regenerates it. Run from the repo root with the venv active
(`pip install -r requirements.txt`). Raw generations and scores are in `results/raw/` (not tracked, see README).

Scoring convention everywhere: completion-only (the entry function body, signature and docstring dropped),
first h=1 position skipped, distinct (context, token) pairs, z = 0 when fewer than 20 pairs are scored (primary).
A second table applies a floor of 5 to every method alike. Confidence intervals are bootstrap over problems
(1000 resamples, seed 0).

| Output | Command | Needs |
| --- | --- | --- |
| `results/robustness_existing.md`, `fig_retention.png` | `python scripts/attack_report.py --methods label:prefix:source ...` (see the file header) | `results/raw/attack_he_*.json` from `scripts/attack_eval.py` |
| `results/pair_survival.md` | `python scripts/pair_survival.py` | tokenizer only |
| `results/norm_notes.md` | written from `python scripts/norm_checks.py` | tokenizer only |
| `results/robustness_k1.md` (floor 20), `robustness_k1_floor5.md` | `scripts/attack_eval.py --source k1_<cell> --detector ...`, then `scripts/attack_rescore.py [--min-tok 5]`, then `scripts/attack_report.py` | K1 JSON (`kaggle/k1_headline`) |
| `results/robustness_k1b.md`, `robustness_k1b_floor5.md` | same, with `k1b_<cell>` sources | K1b JSON (`kaggle/k1b_bfix`) |
| paired bootstrap differences (printed, not saved) | `python scripts/paired_boot.py A=prefix:source B=prefix:source` | rescored attack JSONs |
| `results/iso_pass.md`, `fig_tradeoff.png` | `python scripts/iso_pass.py > results/iso_pass.md` | K1 and K1b JSON and the rescored attack JSONs |
| `results/paraphrase_notes.md` | `python scripts/paraphrase_eval.py --out results/raw/paraphrase_scores.json`, `python scripts/paraphrase_survival.py` | K2 JSON (`kaggle/k2_paraphrase`) |
| `results/pack_detect.md` | `python scripts/pack_detect.py > results/pack_detect.md` | K4 JSON (`kaggle/k4_pack`) |
| `results/qwen_detect.md` | `python scripts/qwen_detect.py > results/qwen_detect.md` | K7 JSON (`kaggle/k7_qwen`, `kaggle/k7b_qwen_base`) |

Kernels are pushed with `python scripts/make_pkg_kernel.py <dir>` followed by `kaggle kernels push -p kaggle/<dir>`.
The kernel builder embeds `src/` so a kernel needs no network access to the repo.

| Kernel | What it ran |
| --- | --- |
| `kaggle/k1_headline` | base, KGW delta 1/2/3, KGW-norm delta 2/3/4, SWEET, B (switch at 0.5), B-norm, HumanEval n=10 |
| `kaggle/k1b_bfix` | B and B-norm with the head switch off, HumanEval n=10 |
| `kaggle/k2_paraphrase` | Llama-3.1-8B-Instruct paraphrase of K1 programs |
| `kaggle/k4_pack` | HumanEvalPack Java and JS, n=5 |
| `kaggle/k7_qwen`, `kaggle/k7b_qwen_base` | Qwen2.5-Coder, instruct and base, HumanEval and MBPP |
| `kaggle/k8_ablate` | structural-only bias, key variance, h and gamma ablations |

| RL runs | Command | Needs |
| --- | --- | --- |
| `results/rl_training.md`, `fig_rl_curves.png` | `python scripts/rl_curves.py > results/rl_training.md` | GRPO logs from `kaggle/k3_rl`, `kaggle/k3c_rl` |
| `results/rl_eval.md`, `fig_rl_budget.png` | `python scripts/rl_eval.py > results/rl_eval.md`; `python scripts/rl_budget_fig.py` | K5 JSON (`kaggle/k5_rl_eval`) |
| `results/rl_select.md` | `python scripts/rl_select.py > results/rl_select.md` | K10 JSON (`kaggle/k10_rl_select`) and K1 |
| `results/mbpp_detect.md` | `python scripts/mbpp_detect.py > results/mbpp_detect.md` | Colab MBPP generations (`colab/mbpp_driver.py`, `scripts/colab_mbpp_run2.sh`) |
| `results/sweet_eval.md` | `python scripts/sweet_entropy_local.py` then `python scripts/sweet_eval.py > results/sweet_eval.md` | K1 SWEET attack JSONs, `kaggle/k11_sweet/inputs.json` |
| idea A seeds 3 and 4 samples | `scripts/colab_rl_gen_run3.sh` (Colab, `colab/rl_gen_driver.py`) | heads from `kaggle/k3d_rl` |
| `results/mbpp_select.md` | `python scripts/mbpp_select.py > results/mbpp_select.md` | local MBPP six-sample cells (`scripts/local_generate.py --task mbpp --cells kgw_d1.0 --n 6 --bs 3`, Apple GPU) |
| `results/qwen_select.md` | `python scripts/qwen_select.py > results/qwen_select.md` | K7b JSON (`kaggle/k7b_qwen_base`) |

| `results/quality_select.md`, `results/quality_ci.md` | `python scripts/logprob_local.py`, then `python scripts/quality_select.py > results/quality_select.md` and `python scripts/quality_ci.py > results/quality_ci.md` | K1 completions (KGW d1, d2, d3), log-probs under OpenCoder-1.5B-Instruct on the Apple GPU |
| `results/qwen_quality.md` | `python scripts/qwen_quality.py > results/qwen_quality.md` | K7b JSON, log-probs under Qwen2.5-Coder-1.5B base on the Apple GPU |
| `results/mbpp_quality.md` | `python scripts/mbpp_quality.py > results/mbpp_quality.md` | local MBPP six-sample cells, log-probs under OpenCoder on the Apple GPU |
| `results/h0_eval.md` | `python scripts/local_generate.py --task humaneval --cells knorm0_d2.0 knorm0_d3.0 --n 5 --bs 3 --out results/raw/local/he_knorm0.json`, then `python scripts/h0_eval.py > results/h0_eval.md` | local, context-free class lists |
| `results/feature_detector.md` | `python scripts/feature_detector.py > results/feature_detector.md` | K2 and K2d paraphrase rows |
