# Held-out paraphrase test of paraphrase-aware selection (prompt B, temperature 0.7)

Selection used paraphrase prompt A at temperature 0.2; these programs are paraphrased with a different prompt and temperature. AUROC vs human solutions paraphrased the same way; 95% CI by bootstrap over problems (1000 resamples, seed 0). `first` is unselected, `robust5` selects on clean and combined-attack z, `para5` also on the prompt-A paraphrase z.

| cell | selection | paraphrase pass rate | floor | AUROC vs paraphrased human |
| --- | --- | --- | --- | --- |
| knorm (norm:struct) | first | 57.3 | 5 | 0.549 [0.503, 0.595] |
| knorm (norm:struct) | first | 57.3 | 20 | 0.497 [0.451, 0.541] |
| knorm (norm:struct) | robust5 | 56.7 | 5 | 0.535 [0.488, 0.585] |
| knorm (norm:struct) | robust5 | 56.7 | 20 | 0.486 [0.445, 0.524] |
| knorm (norm:struct) | para5 | 53.7 | 5 | 0.554 [0.505, 0.602] |
| knorm (norm:struct) | para5 | 53.7 | 20 | 0.522 [0.478, 0.567] |
| kgw (kgw) | first | 51.8 | 5 | 0.512 [0.457, 0.568] |
| kgw (kgw) | first | 51.8 | 20 | 0.515 [0.459, 0.570] |
| kgw (kgw) | robust5 | 54.3 | 5 | 0.534 [0.482, 0.590] |
| kgw (kgw) | robust5 | 54.3 | 20 | 0.537 [0.481, 0.594] |
| kgw (kgw) | para5 | 51.2 | 5 | 0.520 [0.457, 0.580] |
| kgw (kgw) | para5 | 51.2 | 20 | 0.526 [0.463, 0.584] |

## Paired differences (para5 minus baseline), same problems

| cell | baseline | floor | difference in AUROC |
| --- | --- | --- | --- |
| knorm | first | 5 | +0.004 [-0.036, +0.047] |
| knorm | first | 20 | +0.024 [-0.019, +0.065] |
| knorm | robust5 | 5 | +0.019 [-0.026, +0.061] |
| knorm | robust5 | 20 | +0.036 [-0.002, +0.078] |
| kgw | first | 5 | +0.008 [-0.048, +0.054] |
| kgw | first | 20 | +0.011 [-0.044, +0.058] |
| kgw | robust5 | 5 | -0.014 [-0.070, +0.039] |
| kgw | robust5 | 20 | -0.011 [-0.065, +0.039] |
