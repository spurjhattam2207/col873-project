# Best-of-k on MBPP-test (OpenCoder-1.5B-Instruct, KGW, floor 5, six samples per problem, Apple GPU)

Robust pick among k random samples (mean of 30 subsets); AUROC vs the human canonical solutions on clean and combined-attack text; k=1 is an unselected sample.

| cell | k | pass@1 | clean | combo |
| --- | --- | --- | --- | --- |
| kgw_d1.0 | 1 | 55.7 | 0.552 | 0.592 |
| kgw_d1.0 | 3 | 54.6 | 0.596 | 0.652 |
| kgw_d1.0 | 5 | 54.1 | 0.611 | 0.673 |
| kgw_d1.0 | 6 | 54.0 | 0.616 | 0.680 |
