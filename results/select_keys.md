# Second and third key: KGW vs KGW-norm, with best-of-k selection (K9, HumanEval n=10, floor 5)

AUROC vs human scored with the same key; clean and combined attack; k=1 is the unselected pool. Robust pick = highest min(clean z, combo z) among k random samples of the 10 (mean of 30 subsets).

| key | method | k | pass@1 | clean | combo |
| --- | --- | --- | --- | --- | --- |
| 102 | KGW d3 | 1 (pool) | 53.5 | 0.786 | 0.652 |
| 102 | KGW d3 | 3 | 52.7 | 0.818 | 0.743 |
| 102 | KGW d3 | 5 | 51.3 | 0.837 | 0.777 |
| 102 | KGW d3 | 10 | 48.3 | 0.859 | 0.810 |
| 102 | KGW-norm struct d3 | 1 (pool) | 57.6 | 0.636 | 0.592 |
| 102 | KGW-norm struct d3 | 3 | 58.1 | 0.703 | 0.663 |
| 102 | KGW-norm struct d3 | 5 | 58.1 | 0.726 | 0.686 |
| 102 | KGW-norm struct d3 | 10 | 57.7 | 0.752 | 0.713 |
| 102 | KGW-norm all d3 | 1 (pool) | 57.6 | 0.701 | 0.598 |
| 102 | KGW-norm all d3 | 3 | 56.6 | 0.757 | 0.676 |
| 102 | KGW-norm all d3 | 5 | 55.4 | 0.776 | 0.705 |
| 102 | KGW-norm all d3 | 10 | 53.4 | 0.797 | 0.735 |
| 103 | KGW d3 | 1 (pool) | 57.4 | 0.793 | 0.636 |
| 103 | KGW d3 | 3 | 57.9 | 0.838 | 0.719 |
| 103 | KGW d3 | 5 | 57.4 | 0.853 | 0.748 |
| 103 | KGW d3 | 10 | 57.9 | 0.863 | 0.776 |
| 103 | KGW-norm struct d3 | 1 (pool) | 57.9 | 0.636 | 0.607 |
| 103 | KGW-norm struct d3 | 3 | 58.1 | 0.722 | 0.700 |
| 103 | KGW-norm struct d3 | 5 | 55.5 | 0.751 | 0.730 |
| 103 | KGW-norm struct d3 | 10 | 53.2 | 0.778 | 0.761 |
| 103 | KGW-norm all d3 | 1 (pool) | 57.9 | 0.681 | 0.607 |
| 103 | KGW-norm all d3 | 3 | 54.9 | 0.746 | 0.685 |
| 103 | KGW-norm all d3 | 5 | 54.2 | 0.765 | 0.712 |
| 103 | KGW-norm all d3 | 10 | 50.9 | 0.784 | 0.737 |
