# Quality-aware best-of-5 on Qwen2.5-Coder-1.5B base (HumanEval, KGW, floor 5)

All five samples per problem. `pool` is the unselected samples; `robust` the highest min(clean z, combined-attack z); `quality+z` keeps the more likely half (mean token log-probability) and then the robust best; `logprob only` the most likely sample.

| cell | strategy | pass@1 | clean | combo |
| --- | --- | --- | --- | --- |
| kgw_d2 | pool | 35.1 | 0.700 | 0.679 |
| kgw_d2 | robust | 31.7 | 0.784 | 0.781 |
| kgw_d2 | quality+z | 35.4 | 0.728 | 0.729 |
| kgw_d2 | logprob only | 36.0 | 0.667 | 0.668 |
| kgw_d3 | pool | 25.9 | 0.771 | 0.725 |
| kgw_d3 | robust | 23.2 | 0.852 | 0.828 |
| kgw_d3 | quality+z | 22.0 | 0.790 | 0.782 |
| kgw_d3 | logprob only | 27.4 | 0.715 | 0.709 |
