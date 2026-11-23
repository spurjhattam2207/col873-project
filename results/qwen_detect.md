# Qwen2.5-Coder-1.5B-Instruct: clean detection

Raw-prompt harness (no chat template), n=5, completion-only text, h=1 with dedupe. AUROC of the watermarked cell against human canonical solutions and against the base samples; z=0 under the floor. 95% CI over problems (1000 resamples, seed 0).

## humaneval

| cell | pass@1 | detector | floor | AUROC vs human | AUROC vs base |
| --- | --- | --- | --- | --- | --- |
| kgw_d2 | 11.1 | kgw | 20 | 0.678 [0.619, 0.731] | 0.696 |
| kgw_d2 | 11.1 | kgw | 5 | 0.703 [0.649, 0.756] | 0.716 |
| kgw_d3 | 8.4 | kgw | 20 | 0.769 [0.723, 0.812] | 0.795 |
| kgw_d3 | 8.4 | kgw | 5 | 0.812 [0.768, 0.851] | 0.847 |
| knorm_d3 | 10.5 | norm:struct | 20 | 0.551 [0.514, 0.589] | 0.530 |
| knorm_d3 | 10.5 | norm:struct | 5 | 0.650 [0.593, 0.700] | 0.591 |
| knorm_d3 | 10.5 | norm:all | 20 | 0.640 [0.593, 0.690] | 0.607 |
| knorm_d3 | 10.5 | norm:all | 5 | 0.694 [0.634, 0.742] | 0.638 |

Base pass@1 14.1, syntax errors 0.9%.

## mbpp

| cell | pass@1 | detector | floor | AUROC vs human | AUROC vs base |
| --- | --- | --- | --- | --- | --- |
| kgw_d2 | 47.3 | kgw | 20 | 0.766 [0.743, 0.789] | 0.777 |
| kgw_d2 | 47.3 | kgw | 5 | 0.768 [0.745, 0.790] | 0.781 |
| kgw_d3 | 41.9 | kgw | 20 | 0.862 [0.844, 0.879] | 0.870 |
| kgw_d3 | 41.9 | kgw | 5 | 0.865 [0.847, 0.883] | 0.875 |
| knorm_d3 | 42.4 | norm:struct | 20 | 0.589 [0.567, 0.612] | 0.577 |
| knorm_d3 | 42.4 | norm:struct | 5 | 0.715 [0.691, 0.740] | 0.713 |
| knorm_d3 | 42.4 | norm:all | 20 | 0.758 [0.734, 0.782] | 0.774 |
| knorm_d3 | 42.4 | norm:all | 5 | 0.780 [0.756, 0.805] | 0.785 |

Base pass@1 51.1, syntax errors 2.5%.

