# Inventory of existing raw generations (Phase 0)

All paths are in `results/raw/` of the main checkout (untracked there, 14 GB; not copied). Everything the extensions need as
input already exists; the only new generation is C1 (Qwen2.5-Coder-1.5B-Instruct with the chat template).

| Needed | Where | Notes |
| --- | --- | --- |
| KGW delta 1, 2, 3 and KGW-norm delta 3 (HumanEval, 10 samples per problem, default key) | `k1/k1_0.json` cells `kgw_d1.0`, `kgw_d2.0`, `kgw_d3.0`, `knorm_d3.0` | `gens[problem][sample]`, `passed`, `syntax`. KGW-norm struct and all are two detectors on the same `knorm_d3.0` texts. Also `base`, `knorm_d2.0`, `knorm_d4.0` |
| Human solutions | HumanEval `canonical_solution` via `src/evalgen.load_task`; attacked copies in `attack_he_human.json` | |
| Combo-attacked versions | not stored for 10 samples (older files hold n=2); recomputed by `ext/prep_m1.py` | same attack functions, black through its Python API (z identical to the stored values: max difference 0.0 on the 328 stored samples) |
| Paraphrase prompt A | `k2/k2_paraphrase.json` (one sample for human, base, kgw d2, kgw d3, knorm d3, sweet, head); `k2c/k2c_paraphrase.json` (5 samples each for kgw d3 and knorm d3) | no kgw d1, no other cells |
| Paraphrase prompt B (held out) | `k2d/k2d_paraphrase.json`: human, and first / robust5 / para5 picks of kgw d3 and knorm d3 | picks only, not all 10 samples; not for delta 1, 2 |
| Idea-A head samples, 4 seeds, 200 steps, 10 per problem | `k10/k10_0.json` (`A_200`, `A_s2_200`), `k10b/rlgen_A_s3_200.json`, `k10b/rlgen_A_s4_200.json` | heads in `k3`, `k3c`, `k3d` |
| Log-probs under OpenCoder | `logprobs_kgw_d{1,2,3}.json` | none for knorm d3 or the heads: computed in M4 / C2 |
| Raw generations with key and delta stored | not in the old repo | the new C1 run writes them (`results_ext/raw/c1_*.jsonl.gz`) |

## Gaps that limit the extension conditions

* M1 / M2 paraphrase B: only kgw d3 and knorm d3 (first and robust5 picks) exist. The delta 1 and 2 and the best-of-10 pooled pick
  have no prompt-B paraphrase. A regeneration with Llama-3.1-8B needs the two T4s for a long time; it is reported as not run, not estimated.
* M2 paraphrase A: kgw d2, kgw d3, knorm d3 (one sample per problem), plus 5 samples per problem for kgw d3 and knorm d3.
* M3 needs paraphrases of all 10 candidates: only prompt A for 5 candidates of kgw d3 / knorm d3 exist (see SUMMARY M3).
