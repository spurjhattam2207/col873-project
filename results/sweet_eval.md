# SWEET detection (HumanEval, OpenCoder-1.5B-Instruct, default key)

The detector keeps only positions with entropy at least tau and needs the language model at detection, unlike KGW-norm. AUROC vs human code on clean and attacked text; floors 20 and 5 on distinct scored pairs; 95% CI over problems for the clean value.

| cell | pass@1 | floor | clean | black | ruff | strip | rename | combo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sweet_t0.9_d2.0 | 61.4 | 20 | 0.515 [0.505, 0.529] | 0.518 | 0.518 | 0.506 | 0.539 | 0.515 |
| sweet_t0.9_d2.0 | 61.4 | 5 | 0.656 [0.603, 0.708] | 0.655 | 0.655 | 0.633 | 0.635 | 0.600 |
| sweet_t0.9_d3.0 | 58.5 | 20 | 0.518 [0.508, 0.530] | 0.520 | 0.520 | 0.509 | 0.548 | 0.517 |
| sweet_t0.9_d3.0 | 58.5 | 5 | 0.684 [0.632, 0.730] | 0.682 | 0.682 | 0.664 | 0.668 | 0.616 |
| sweet_t0.6_d3.0 | 54.3 | 20 | 0.559 [0.525, 0.591] | 0.570 | 0.570 | 0.536 | 0.581 | 0.538 |
| sweet_t0.6_d3.0 | 54.3 | 5 | 0.728 [0.677, 0.775] | 0.705 | 0.705 | 0.714 | 0.699 | 0.622 |
