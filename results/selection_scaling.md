# Selection scaling: AUROC and pass@1 against k (HumanEval, OpenCoder-1.5B-Instruct)

Robust pick among k random samples of the 10 per problem, averaged over 30 random subsets; floor 5; AUROC vs human on clean and combined-attack text. k=1 is an unselected single sample.

| cell | k | pass@1 | AUROC clean | AUROC combo |
| --- | --- | --- | --- | --- |
| k1_knorm_d3.0 (norm:struct) | 1 | 57.7 | 0.679 | 0.657 |
| k1_knorm_d3.0 (norm:struct) | 2 | 57.1 | 0.726 | 0.707 |
| k1_knorm_d3.0 (norm:struct) | 3 | 56.0 | 0.748 | 0.729 |
| k1_knorm_d3.0 (norm:struct) | 5 | 55.1 | 0.771 | 0.754 |
| k1_knorm_d3.0 (norm:struct) | 7 | 53.4 | 0.787 | 0.769 |
| k1_knorm_d3.0 (norm:struct) | 10 | 51.8 | 0.801 | 0.785 |
| k1_kgw_d3.0 (kgw) | 1 | 49.9 | 0.752 | 0.630 |
| k1_kgw_d3.0 (kgw) | 2 | 48.8 | 0.769 | 0.671 |
| k1_kgw_d3.0 (kgw) | 3 | 48.1 | 0.782 | 0.697 |
| k1_kgw_d3.0 (kgw) | 5 | 47.4 | 0.803 | 0.720 |
| k1_kgw_d3.0 (kgw) | 7 | 46.8 | 0.815 | 0.734 |
| k1_kgw_d3.0 (kgw) | 10 | 46.0 | 0.823 | 0.746 |
