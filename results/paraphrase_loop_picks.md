# Paraphrase-aware best-of-5 (in-sample under paraphrase prompt A; not the held-out test)

First 5 samples per problem, floor 5. AUROC vs human paraphrased with the same prompt, 95% CI over problems. `first` is unselected, `robust5` selects on clean and combined-attack z, `para5` also on the paraphrase z. These numbers are in-sample for para5 (it selects on the same paraphrase); the held-out prompt-B test is separate.

| cell | selection | pass@1 | clean | combo | paraphrase A |
| --- | --- | --- | --- | --- | --- |
| knorm_d3.0 (norm:struct) | first | 57.9 | 0.694 [0.648, 0.740] | 0.670 [0.622, 0.717] | 0.563 [0.517, 0.607] |
| knorm_d3.0 (norm:struct) | robust5 | 56.1 | 0.783 [0.742, 0.822] | 0.766 [0.727, 0.805] | 0.591 [0.544, 0.636] |
| knorm_d3.0 (norm:struct) | para5 | 57.3 | 0.749 [0.706, 0.794] | 0.733 [0.692, 0.774] | 0.680 [0.639, 0.722] |
| kgw_d3.0 (kgw) | first | 53.0 | 0.751 [0.705, 0.794] | 0.606 [0.562, 0.653] | 0.564 [0.516, 0.617] |
| kgw_d3.0 (kgw) | robust5 | 49.4 | 0.803 [0.764, 0.845] | 0.712 [0.665, 0.755] | 0.565 [0.517, 0.612] |
| kgw_d3.0 (kgw) | para5 | 51.2 | 0.802 [0.760, 0.840] | 0.700 [0.657, 0.746] | 0.641 [0.594, 0.688] |
