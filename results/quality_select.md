# Quality-aware best-of-k (HumanEval, OpenCoder-1.5B-Instruct, KGW, floor 5)

Among k random samples per problem (mean of 30 subsets): `robust` picks the highest min(clean z, combined-attack z); `quality+z` first keeps the more likely half of the candidates by the model's mean token log-probability and then picks the robust best; `logprob only` picks the most likely sample. AUROC vs human on clean and combined-attack text.

| cell | k | strategy | pass@1 | clean | combo |
| --- | --- | --- | --- | --- | --- |
| kgw_d1.0 | 5 | robust | 62.2 | 0.693 | 0.660 |
| kgw_d1.0 | 5 | quality+z | 67.4 | 0.655 | 0.615 |
| kgw_d1.0 | 5 | logprob only | 70.1 | 0.613 | 0.563 |
| kgw_d1.0 | 10 | robust | 61.6 | 0.716 | 0.688 |
| kgw_d1.0 | 10 | quality+z | 68.3 | 0.665 | 0.630 |
| kgw_d1.0 | 10 | logprob only | 70.7 | 0.617 | 0.571 |
| kgw_d2.0 | 5 | robust | 57.0 | 0.756 | 0.698 |
| kgw_d2.0 | 5 | quality+z | 62.8 | 0.723 | 0.653 |
| kgw_d2.0 | 5 | logprob only | 64.9 | 0.679 | 0.590 |
| kgw_d2.0 | 10 | robust | 56.6 | 0.781 | 0.731 |
| kgw_d2.0 | 10 | quality+z | 63.4 | 0.736 | 0.676 |
| kgw_d2.0 | 10 | logprob only | 65.2 | 0.679 | 0.594 |
| kgw_d3.0 | 5 | robust | 46.7 | 0.804 | 0.721 |
| kgw_d3.0 | 5 | quality+z | 52.8 | 0.773 | 0.680 |
| kgw_d3.0 | 5 | logprob only | 56.1 | 0.748 | 0.619 |
| kgw_d3.0 | 10 | robust | 46.0 | 0.824 | 0.746 |
| kgw_d3.0 | 10 | quality+z | 53.7 | 0.781 | 0.696 |
| kgw_d3.0 | 10 | logprob only | 58.5 | 0.742 | 0.617 |
