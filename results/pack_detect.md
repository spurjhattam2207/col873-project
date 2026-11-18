# HumanEvalPack Java and JS: clean detection

Completion-only text, h=1 with dedupe. AUROC of the watermarked cell against human canonical solutions (and against the unwatermarked base samples); z=0 under the floor. 95% CI by bootstrap over problems (1000 resamples, seed 0). n=5 samples per problem.

## java

| cell | pass@1 | detector | floor | AUROC vs human | AUROC vs base |
| --- | --- | --- | --- | --- | --- |
| kgw_d3 | 47.1 | kgw | 20 | 0.848 [0.810, 0.886] | 0.850 |
| kgw_d3 | 47.1 | kgw | 5 | 0.867 [0.835, 0.899] | 0.871 |
| knorm_d3 | 50.0 | norm:struct | 20 | 0.659 [0.618, 0.701] | 0.600 |
| knorm_d3 | 50.0 | norm:struct | 5 | 0.705 [0.669, 0.745] | 0.669 |
| knorm_d3 | 50.0 | norm:all | 20 | 0.743 [0.704, 0.786] | 0.723 |
| knorm_d3 | 50.0 | norm:all | 5 | 0.758 [0.720, 0.796] | 0.740 |
| kgw_d3 | 47.1 | norm:struct | 20 | 0.509 [0.465, 0.553] | 0.444 |
| kgw_d3 | 47.1 | norm:struct | 5 | 0.511 [0.468, 0.551] | 0.472 |
| knorm_d3 | 50.0 | kgw | 20 | 0.548 [0.501, 0.595] | 0.542 |
| knorm_d3 | 50.0 | kgw | 5 | 0.543 [0.492, 0.592] | 0.540 |

## js

| cell | pass@1 | detector | floor | AUROC vs human | AUROC vs base |
| --- | --- | --- | --- | --- | --- |
| kgw_d3 | 49.0 | kgw | 20 | 0.859 [0.823, 0.891] | 0.845 |
| kgw_d3 | 49.0 | kgw | 5 | 0.894 [0.860, 0.923] | 0.884 |
| knorm_d3 | 51.0 | norm:struct | 20 | 0.718 [0.672, 0.766] | 0.613 |
| knorm_d3 | 51.0 | norm:struct | 5 | 0.792 [0.744, 0.834] | 0.742 |
| knorm_d3 | 51.0 | norm:all | 20 | 0.793 [0.747, 0.835] | 0.773 |
| knorm_d3 | 51.0 | norm:all | 5 | 0.808 [0.766, 0.848] | 0.798 |
| kgw_d3 | 49.0 | norm:struct | 20 | 0.593 [0.543, 0.643] | 0.461 |
| kgw_d3 | 49.0 | norm:struct | 5 | 0.580 [0.529, 0.629] | 0.495 |
| knorm_d3 | 51.0 | kgw | 20 | 0.519 [0.471, 0.567] | 0.474 |
| knorm_d3 | 51.0 | kgw | 5 | 0.517 [0.465, 0.564] | 0.477 |

