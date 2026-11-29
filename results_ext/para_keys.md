# Key-permutation test on pooled paraphrased sets (KGW d3, floor 20)

300 draws of N distinct problems; 200 random keys; p = (1 + #keys with z >= default-key z) / 201. Prompt A is the paraphrase prompt used in selection experiments, prompt B the held-out one (T = 0.7). The paraphrased human solutions are scored the same way.

| prompt | N | set | detected at p<=0.01 | median p | AUROC vs paraphrased human under random keys | mean default-key z |
|---|---|---|---|---|---|---|
| A | 20 | human | 1.0% | 0.498 | nan | +0.06 |
| A | 20 | KGW d3 first sample | 7.7% | 0.139 | 0.810 | +1.12 |
| A | 20 | KGW d3 robust pick | 8.0% | 0.127 | 0.809 | +1.16 |
| A | 100 | human | 0.0% | 0.398 | nan | +0.35 |
| A | 100 | KGW d3 first sample | 35.0% | 0.022 | 0.960 | +1.97 |
| A | 100 | KGW d3 robust pick | 63.3% | 0.010 | 0.986 | +2.34 |
| B | 20 | human | 0.0% | 0.557 | nan | -0.06 |
| B | 20 | KGW d3 first sample | 1.7% | 0.530 | 0.497 | +0.01 |
| B | 20 | KGW d3 robust pick | 1.3% | 0.378 | 0.605 | +0.33 |
| B | 100 | human | 0.0% | 0.393 | nan | +0.33 |
| B | 100 | KGW d3 first sample | 0.0% | 0.363 | 0.623 | +0.36 |
| B | 100 | KGW d3 robust pick | 0.7% | 0.241 | 0.749 | +0.80 |
