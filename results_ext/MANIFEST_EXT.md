# Manifest of extension outputs

Run from the repo root with the project venv (`pip install -r requirements.txt -r ext/requirements_ext.txt`). Raw inputs are `results/raw/` of the main checkout.
Shared caches (built once): `python -m ext.prep_m1` (attacked texts, `results_ext/raw/texts.jsonl.gz`, `index.json.gz`), `python -m ext.pairs` (distinct scored pairs, `pairs.pkl.gz`),
`python -m ext.prep_paraA`, `python -m ext.prep_m4`, `python -m ext.c2_prep`. Tests: `pytest tests ext/tests`.

| Output | Command | Needs |
| --- | --- | --- |
| `results_ext/c2_heldout.md` | `python -m ext.c2_prep` then `python -m ext.c2_eval > results_ext/c2_heldout.md` | K1 samples; `results_ext/raw/lp_knorm_d3.0.jsonl` from `python -m ext.lp_local knorm_d3.0` (Apple GPU) and `results/raw/logprobs_kgw_d*.json` |
| `results_ext/m2_pooled.md`, `m2_pooled.json`, `fig_m2_pooled.png` | `python -m ext.m2` | caches above |
| `results_ext/m1_ewd_floor{20,5}.md`, `m1_variants_floor{20,5}.md`, `fig_m1_frontier.png` | `python -m ext.m1_local m1_gen 8`, `python -m ext.m1_local m1_proxy 16` (rename outputs to `results_ext/raw/m1_gen.jsonl`, `m1_proxy.jsonl`), then `python -m ext.m1_eval` | `results_ext/raw/texts.jsonl.gz`, caches; Kaggle alternative: `ext/kaggle/m1m4` (never started) |
| `results_ext/m3_gate.md` | `python -m ext.m3_gate > results_ext/m3_gate.md` | K1 samples, `k2c` paraphrases |
| `results_ext/m4_heads.md` | `python -m ext.m4_local` (log-probs), `python -m ext.prep_m4`, `python -m ext.m4_eval > results_ext/m4_heads.md` | `k10`, `k10b` head samples |
