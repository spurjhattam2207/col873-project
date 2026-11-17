# Llama-3.1-8B paraphrase attack (K2), HumanEval

Setup: one sample per problem (164) for human, base, KGW d2/d3, KGW-norm d3, SWEET t0.9 d3, B-norm m64 d3. Prompt in `configs/paraphrase_prompt.txt`, temperature 0.2, fp16 over both T4s. Scoring: entry-function body, docstring dropped, same detectors as the attack suite; negatives are paraphrased human programs. SWEET and the B-norm cell are not scored here (SWEET needs the K5 pass; the B-norm cell is the K1 thr-0.5 cell that scores about 2 tokens).

Pass rate of the paraphrased program: human 0.811, base 0.671, KGW d2 0.579, KGW d3 0.573, KGW-norm d3 0.622, SWEET t0.9 d3 0.561, B-norm m64 d3 0.652 (1147 of 1148 paraphrases had a code block).

AUROC vs paraphrased human (all samples; functional-only in brackets, floor 20 / floor 5):

| method | floor 20 | floor 5 |
| --- | --- | --- |
| KGW d2 | 0.513 [0.532] | 0.506 [0.513] |
| KGW d3 | 0.550 [0.543] | 0.548 [0.537] |
| KGW-norm d3 struct | 0.531 [0.546] | 0.562 [0.570] |
| KGW-norm d3 all | 0.547 [0.540] | 0.532 [0.518] |

Result: every detector is near chance after a paraphrase (0.51 to 0.57), norm seeding included. Negative result, no rerun.

Cause (scripts/paraphrase_survival.py, programs with at least 5 original pairs): a paraphrase keeps 67% of KGW-norm struct pairs (human 61%, KGW d3 65%), 60% of all-token norm pairs and 54% of KGW previous-token pairs. So norm contexts survive restructuring better than raw token pairs, but a third of the pairs are gone and the paraphrase adds new pairs that are green at chance. The clean signal was already modest (AUROC 0.68 at floor 5), so after this dilution little is left. Norm seeding fixes formatting and renaming, not rewriting.

Side finding: the paraphraser breaks watermarked code more often than human code (pass 0.57 to 0.62 against 0.81), partly because the watermarked samples were less correct to begin with (pass@1 0.50 to 0.59 vs 0.67 for the base samples; base paraphrase pass 0.67).

Not checked: one paraphrase prompt, one paraphraser, one sample per problem, so the CI on these AUROCs is wide (about plus or minus 0.06 at n=164).
