# Paraphrase attack on best-of-k selected programs (held-out attack)

Llama-3.1-8B-Instruct paraphrase of the robust picks (K1 cells, default key). AUROC vs paraphrased human code, 95% CI by bootstrap over problems; floors on distinct scored pairs. The unselected programs scored 0.51 to 0.57 (`results/paraphrase_notes.md`).

| selected cell | paraphrase pass rate | detector | floor | AUROC vs paraphrased human |
| --- | --- | --- | --- | --- |
| knormS3_robust | 53.0 | norm:struct | 20 | 0.543 [0.503, 0.584] |
| knormS3_robust | 53.0 | norm:struct | 5 | 0.589 [0.544, 0.633] |
| knormA3_robust | 54.3 | norm:all | 20 | 0.575 [0.523, 0.622] |
| knormA3_robust | 54.3 | norm:all | 5 | 0.569 [0.519, 0.618] |
| kgw3_robust | 57.3 | kgw | 20 | 0.578 [0.527, 0.630] |
| kgw3_robust | 57.3 | kgw | 5 | 0.572 [0.516, 0.619] |
| kgw2_robust | 63.4 | kgw | 20 | 0.545 [0.496, 0.591] |
| kgw2_robust | 63.4 | kgw | 5 | 0.541 [0.493, 0.590] |
