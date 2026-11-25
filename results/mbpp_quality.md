# Quality-aware best-of-6 on MBPP-test (OpenCoder-1.5B-Instruct, KGW, floor 5)

All six samples per problem. `quality+z` keeps the three most likely samples (mean token log-probability), then the robust best.

| cell | strategy | pass@1 | clean | combo |
| --- | --- | --- | --- | --- |
| kgw_d1.0 | pool | 55.7 | 0.551 | 0.590 |
| kgw_d1.0 | robust | 54.0 | 0.615 | 0.680 |
| kgw_d1.0 | quality+z | 55.4 | 0.579 | 0.628 |
| kgw_d1.0 | logprob only | 58.2 | 0.546 | 0.575 |
| kgw_d1.0 | quality+z minus pool (95% CI) | -0.3 [-1.7, +0.9] | +0.027 [+0.019, +0.037] | +0.038 [+0.029, +0.047] |
| kgw_d2.0 | pool | 54.1 | 0.601 | 0.597 |
| kgw_d2.0 | robust | 52.0 | 0.665 | 0.696 |
| kgw_d2.0 | quality+z | 54.6 | 0.612 | 0.635 |
| kgw_d2.0 | logprob only | 54.8 | 0.574 | 0.578 |
| kgw_d2.0 | quality+z minus pool (95% CI) | +0.5 [-1.1, +1.9] | +0.011 [+0.001, +0.021] | +0.038 [+0.028, +0.049] |
