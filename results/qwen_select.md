# Best-of-k on a second model (Qwen2.5-Coder-1.5B base, HumanEval, KGW, floor 5, five samples per problem)

Robust pick among k random samples (mean of 30 subsets); AUROC vs human solutions on clean and combined-attack text; k=1 is an unselected sample.

| cell | k | pass@1 | clean | combo |
| --- | --- | --- | --- | --- |
| kgw_d2 | 1 | 35.6 | 0.700 | 0.678 |
| kgw_d2 | 3 | 33.3 | 0.759 | 0.755 |
| kgw_d2 | 5 | 31.6 | 0.784 | 0.780 |
| kgw_d3 | 1 | 25.9 | 0.772 | 0.725 |
| kgw_d3 | 3 | 23.6 | 0.830 | 0.803 |
| kgw_d3 | 5 | 23.2 | 0.848 | 0.828 |
