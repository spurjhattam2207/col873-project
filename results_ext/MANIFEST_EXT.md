# Manifest of extension outputs

Run from the repo root with the project venv (`pip install -r requirements.txt -r ext/requirements_ext.txt`). Raw inputs are `results/raw/` of the main checkout.
Shared caches (built once): `python -m ext.prep_m1` (attacked texts, `results_ext/raw/texts.jsonl.gz`, `index.json.gz`), `python -m ext.pairs` (distinct scored pairs, `pairs.pkl.gz`),
`python -m ext.prep_paraA`, `python -m ext.prep_m4`, `python -m ext.c2_prep`. Tests: `pytest` (54 tests; `pytest.ini` limits collection to `tests` and `ext/tests`).

| Output | Command | Needs |
| --- | --- | --- |
| `results_ext/c2_heldout.md` | `python -m ext.c2_prep` then `python -m ext.c2_eval > results_ext/c2_heldout.md` | K1 samples; `results_ext/raw/lp_knorm_d3.0.jsonl` from `python -m ext.lp_local knorm_d3.0` (Apple GPU) and `results/raw/logprobs_kgw_d*.json` |
| `results_ext/m2_pooled.md`, `m2_pooled.json`, `fig_m2_pooled.png` | `python -m ext.m2` | caches above |
| `results_ext/m1_ewd_floor{20,5}.md`, `m1_variants_floor{20,5}.md`, `fig_m1_frontier.png` | `python -m ext.m1_local m1_gen 8`, `python -m ext.m1_local m1_proxy 16` (rename outputs to `results_ext/raw/m1_gen.jsonl`, `m1_proxy.jsonl`), then `python -m ext.m1_eval` | `results_ext/raw/texts.jsonl.gz`, caches; Kaggle alternative: `ext/kaggle/m1m4` (never started) |
| `results_ext/m3_gate.md` | `python -m ext.m3_gate > results_ext/m3_gate.md` | K1 samples, `k2c` paraphrases |
| `results_ext/m4_heads.md` | `python -m ext.m4_local` (log-probs), `python -m ext.prep_m4`, `python -m ext.m4_eval > results_ext/m4_heads.md` | `k10`, `k10b` head samples |
| `results_ext/c1_qwen_chat.md` | generation: `python ext/kaggle/mk_kernel.py c1` then `kaggle kernels push -p ext/kaggle/c1` (or `WM_DEVICE=mps python -m ext.c1_local`); log-probs: `ext/kaggle/c1lp` (or `python -m ext.c1_lp`, needs the Qwen weights locally); table: `python -m ext.c1_eval > results_ext/c1_qwen_chat.md` | `results_ext/raw/c1_*.jsonl.gz`, `c1_lp.jsonl` for the quality+robust rows |
| `results_ext/m1_released_style.md` | inline script in SUMMARY follow-ups (paired CI of the released-EWD-style variant); variants come from `python -m ext.m1_eval` | `m1_gen.jsonl.gz`, `m1_proxy.jsonl.gz` |
| `results_ext/m2_pooled.md` columns for the human null and token / pair units | same command as M2 (`python -m ext.m2`), rerun with `hu_mean`, `hu_sd`, `med_tokens`, `med_pairs` | caches |
| `results_ext/m2_keys.md`, `m2_keys.json` | `python -m ext.m2_keys 300` | caches, `results_ext/raw/texts.jsonl.gz`, K1 samples (`base` cell for the unwatermarked control), log-probs for the picks |
| `results_ext/fig_m2_pooled.png` (2x2, chance bands) | `python -m ext.m2_fig` (from `m2_pooled.json`) | `python -m ext.m2` |
| Qwen weights for `ext.c1_lp` | `curl -L -C - -o /private/tmp/qwen_inst/model.safetensors https://hf-mirror.com/Qwen/Qwen2.5-Coder-1.5B-Instruct/resolve/main/model.safetensors` (+ config, tokenizer files), then `QWEN_DIR=/private/tmp/qwen_inst python -m ext.c1_lp` | hf-mirror was 14x faster than huggingface.co here |
| `results_ext/raw/cv_topk.npz` (git-ignored, 131 MB), `cv_base_*.gz` | `python -m ext.cv_fwd 8` (Apple GPU, about 43 min) | `texts.jsonl.gz`, K1 `base` cell |
| `results_ext/cv_detect_perfn.md`, `cv_detect_pooled.md` | `python -m ext.cv_eval perfn > results_ext/cv_detect_perfn.md`, `python -m ext.cv_eval pooled > results_ext/cv_detect_pooled.md` | `cv_topk.npz`, caches |
| `results_ext/cv_select.md` | `python -m ext.cv_select > results_ext/cv_select.md` | same |
| `results_ext/sel0.md` | `python -m ext.sel0 > results_ext/sel0.md` | `cv_base_*.gz` |
| `results_ext/exact_p.md` | `python -m ext.exact_p > results_ext/exact_p.md` | caches |
| `results_ext/para_keys.md` | `python -m ext.para_keys > results_ext/para_keys.md` | `results/raw/k2*/`, caches |
| `report/main.pdf` (final report, `report/main.tex`, `report/refs.bib`) | `cd report && tectonic main.tex` | `results_ext/fig_m2_pooled.png` and the figures in `results/` |

Raw generations with key, delta and model per record: `results_ext/raw/c1_*.jsonl.gz`. The K1 / K10 samples of the earlier report remain in `results/raw/` of the main checkout (inventory: `INVENTORY.md`).
Uncompressed `m1_gen.jsonl`, `m1_proxy.jsonl` and `c1_*.jsonl` are git-ignored; regenerate with `gunzip -k`.

The original report is tagged `v1-original-report`; the extension drafts were folded into `report/main.tex`.
