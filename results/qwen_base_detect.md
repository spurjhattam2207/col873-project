# Qwen2.5-Coder-1.5B: clean detection

Raw-prompt harness (no chat template), n=5 (HumanEval) and n=2 (MBPP, base run), completion-only text, h=1 with dedupe. AUROC of the watermarked cell against human canonical solutions and against the base samples; z=0 under the floor. 95% CI over problems (1000 resamples, seed 0).

## humaneval

| cell | pass@1 | detector | floor | AUROC vs human | AUROC vs base |
| --- | --- | --- | --- | --- | --- |
| kgw_d2 | 35.1 | kgw | 20 | 0.726 [0.686, 0.767] | 0.732 |
| kgw_d2 | 35.1 | kgw | 5 | 0.749 [0.705, 0.790] | 0.723 |
| kgw_d3 | 25.9 | kgw | 20 | 0.813 [0.775, 0.849] | 0.819 |
| kgw_d3 | 25.9 | kgw | 5 | 0.833 [0.796, 0.868] | 0.813 |
| knorm_d3 | 27.6 | norm:struct | 20 | 0.582 [0.541, 0.624] | 0.568 |
| knorm_d3 | 27.6 | norm:struct | 5 | 0.721 [0.672, 0.766] | 0.713 |
| knorm_d3 | 27.6 | norm:all | 20 | 0.721 [0.675, 0.769] | 0.720 |
| knorm_d3 | 27.6 | norm:all | 5 | 0.779 [0.735, 0.818] | 0.770 |

Base pass@1 43.7, syntax errors 2.7%.

## mbpp

| cell | pass@1 | detector | floor | AUROC vs human | AUROC vs base |
| --- | --- | --- | --- | --- | --- |
| kgw_d2 | 42.2 | kgw | 20 | 0.754 [0.729, 0.779] | 0.824 |
| kgw_d2 | 42.2 | kgw | 5 | 0.758 [0.735, 0.782] | 0.834 |
| kgw_d3 | 31.3 | kgw | 20 | 0.893 [0.877, 0.908] | 0.930 |
| kgw_d3 | 31.3 | kgw | 5 | 0.896 [0.880, 0.910] | 0.935 |
| knorm_d3 | 27.9 | norm:struct | 20 | 0.624 [0.600, 0.646] | 0.629 |
| knorm_d3 | 27.9 | norm:struct | 5 | 0.788 [0.766, 0.809] | 0.802 |
| knorm_d3 | 27.9 | norm:all | 20 | 0.860 [0.841, 0.877] | 0.871 |
| knorm_d3 | 27.9 | norm:all | 5 | 0.887 [0.870, 0.904] | 0.890 |

Base pass@1 54.5, syntax errors 2.6%.

