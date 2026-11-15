# Day-one checks, 15 Nov

**Llama slug.** `metaresearch/llama-3.1`, framework `transformers`, instance `8b-instruct`, version 2. Attach as `model_sources: ["metaresearch/llama-3.1/transformers/8b-instruct/2"]`. Not yet loaded in a kernel.

**Java and Node on Kaggle.** CPU kernel `col873-toolcheck` (log in `results/raw/toolcheck/`): OpenJDK 21.0.12 with `javac`, Node 22.23.4, npm 10.8.2. HumanEvalPack Java and JS can be executed inside the generation kernels, so nothing has to run on the laptop.

**Released CodeTracer checkpoint.** None. The GitHub README only says to train SFT then GRPO (`outputs/rl-model/checkpoint-300` is a local training output), and the ICML page links only to the code repo. The audit of the paper's own head is dropped from K5; the report says so.

**MBPP syntax errors.** See the 15 Nov section of `base_opencoder.md`: 83% are a prose line cut off by the code-fence stop word, 10% truncation, 7% genuine.

**Short samples.** The earlier scripts (`null_kgw.py`, `audit_head.py`) drop samples with under 20 scored tokens. From now on the primary numbers keep them with z = 0 (undetectable); dropped-sample numbers are a secondary column. `scripts/attack_eval.py` already does this.

**Cached generations** (all OpenCoder-1.5B-Instruct, temp 0.2 unless noted, in `results/raw/`):

| source | file | HumanEval | MBPP |
| --- | --- | --- | --- |
| base | opencoder_base_n5.json | n=5 | n=5 |
| KGW delta 1, 2, 3 | wllm_humaneval.json | n=2 | none |
| RL run 1 (z-only) | head_eval/head_eval.json | n=5 | n=5 |
| RL run 2 (contrastive) | head_eval_contrast/head_eval.json | n=5 | n=5 |
| B sweep, m in {2,4,8,16} x delta 1..3 | keyed_sweep/keyed_sweep.json | n=1 | none |
| B ablation (m 8/64/1024, thresholds) | keyed_ablate/keyed_ablate.json | n=1 | none |
| human canonical | from the datasets | 1 | 1 |

RL heads are in `grpo_contrast/` and `head_sft.pt`; run 1 head is under `grpo_run1/`. Note that the RL and base samples were generated with the head's processor but `delta` effect is nil by the audit, so their text is close to base.
