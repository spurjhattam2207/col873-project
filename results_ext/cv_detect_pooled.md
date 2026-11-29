
## Pooled (author level), clean text, floor 20, 200 draws per N, 100-key permutation null

`AUROC` vs the human sets under the default key; `AUROC vs key null` vs the human pooled z under the random keys; `TPR p<=0.01` = share of sets whose default-key z exceeds that of all but 1% of the random keys (min p = 1/101).

| N | set | stat | AUROC | AUROC vs key null | TPR p<=0.01 | human mean / SD over keys | human FPR p<=0.01 |
|---|---|---|---|---|---|---|---|
| 5 | unwatermarked | plain | 0.608 | 0.494 | 0.5% | -0.03 / 1.00 | 0.0% |
| 5 | kgw_d1.0 | plain | 0.783 | 0.668 | 3.5% | -0.03 / 1.00 | 0.0% |
| 5 | kgw_d2.0 | plain | 0.895 | 0.809 | 14.0% | -0.03 / 1.00 | 0.0% |
| 5 | kgw_d3.0 | plain | 0.968 | 0.928 | 45.5% | -0.03 / 1.00 | 0.0% |
| 5 | kgw_d1.0 best-of-10 robust | plain | 0.913 | 0.820 | 8.0% | -0.03 / 1.00 | 0.0% |
| 5 | kgw_d3.0 best-of-10 robust | plain | 0.997 | 0.984 | 68.5% | -0.03 / 1.00 | 0.0% |
| 5 | unwatermarked | z_cv no prompt | 0.543 | 0.446 | 0.0% | +0.01 / 1.08 | 0.5% |
| 5 | kgw_d1.0 | z_cv no prompt | 0.816 | 0.746 | 10.5% | +0.01 / 1.08 | 0.5% |
| 5 | kgw_d2.0 | z_cv no prompt | 0.930 | 0.894 | 37.5% | +0.01 / 1.08 | 0.5% |
| 5 | kgw_d3.0 | z_cv no prompt | 0.978 | 0.965 | 74.0% | +0.01 / 1.08 | 0.5% |
| 5 | kgw_d1.0 best-of-10 robust | z_cv no prompt | 0.878 | 0.823 | 16.0% | +0.01 / 1.08 | 0.5% |
| 5 | kgw_d3.0 best-of-10 robust | z_cv no prompt | 0.999 | 0.997 | 92.0% | +0.01 / 1.08 | 0.5% |
| 5 | unwatermarked | z_cv prompt | 0.469 | 0.417 | 0.0% | +0.02 / 1.26 | 0.5% |
| 5 | kgw_d1.0 | z_cv prompt | 0.909 | 0.864 | 38.5% | +0.02 / 1.26 | 0.5% |
| 5 | kgw_d2.0 | z_cv prompt | 0.986 | 0.977 | 88.0% | +0.02 / 1.26 | 0.5% |
| 5 | kgw_d3.0 | z_cv prompt | 0.994 | 0.992 | 96.0% | +0.02 / 1.26 | 0.5% |
| 5 | kgw_d1.0 best-of-10 robust | z_cv prompt | 0.935 | 0.897 | 47.5% | +0.02 / 1.26 | 0.5% |
| 5 | kgw_d3.0 best-of-10 robust | z_cv prompt | 0.999 | 0.998 | 98.5% | +0.02 / 1.26 | 0.5% |
| 20 | unwatermarked | plain | 0.670 | 0.389 | 0.0% | -0.05 / 0.99 | 0.0% |
| 20 | kgw_d1.0 | plain | 0.917 | 0.726 | 3.5% | -0.05 / 0.99 | 0.0% |
| 20 | kgw_d2.0 | plain | 0.995 | 0.957 | 38.0% | -0.05 / 0.99 | 0.0% |
| 20 | kgw_d3.0 | plain | 1.000 | 0.998 | 91.5% | -0.05 / 0.99 | 0.0% |
| 20 | kgw_d1.0 best-of-10 robust | plain | 0.984 | 0.902 | 16.5% | -0.05 / 0.99 | 0.0% |
| 20 | kgw_d3.0 best-of-10 robust | plain | 1.000 | 1.000 | 99.0% | -0.05 / 0.99 | 0.0% |
| 20 | unwatermarked | z_cv no prompt | 0.620 | 0.357 | 0.0% | -0.01 / 1.10 | 0.0% |
| 20 | kgw_d1.0 | z_cv no prompt | 0.968 | 0.860 | 13.0% | -0.01 / 1.10 | 0.0% |
| 20 | kgw_d2.0 | z_cv no prompt | 1.000 | 0.995 | 87.5% | -0.01 / 1.10 | 0.0% |
| 20 | kgw_d3.0 | z_cv no prompt | 1.000 | 1.000 | 99.5% | -0.01 / 1.10 | 0.0% |
| 20 | kgw_d1.0 best-of-10 robust | z_cv no prompt | 0.993 | 0.946 | 40.0% | -0.01 / 1.10 | 0.0% |
| 20 | kgw_d3.0 best-of-10 robust | z_cv no prompt | 1.000 | 1.000 | 100.0% | -0.01 / 1.10 | 0.0% |
| 20 | unwatermarked | z_cv prompt | 0.463 | 0.317 | 0.0% | -0.01 / 1.28 | 0.0% |
| 20 | kgw_d1.0 | z_cv prompt | 0.993 | 0.968 | 80.5% | -0.01 / 1.28 | 0.0% |
| 20 | kgw_d2.0 | z_cv prompt | 1.000 | 1.000 | 99.0% | -0.01 / 1.28 | 0.0% |
| 20 | kgw_d3.0 | z_cv prompt | 1.000 | 1.000 | 100.0% | -0.01 / 1.28 | 0.0% |
| 20 | kgw_d1.0 best-of-10 robust | z_cv prompt | 0.998 | 0.983 | 88.0% | -0.01 / 1.28 | 0.0% |
| 20 | kgw_d3.0 best-of-10 robust | z_cv prompt | 1.000 | 1.000 | 100.0% | -0.01 / 1.28 | 0.0% |
| 100 | unwatermarked | plain | 0.839 | 0.414 | 0.0% | -0.02 / 0.97 | 0.0% |
| 100 | kgw_d1.0 | plain | 1.000 | 0.939 | 23.0% | -0.02 / 0.97 | 0.0% |
| 100 | kgw_d2.0 | plain | 1.000 | 1.000 | 99.0% | -0.02 / 0.97 | 0.0% |
| 100 | kgw_d3.0 | plain | 1.000 | 1.000 | 100.0% | -0.02 / 0.97 | 0.0% |
| 100 | kgw_d1.0 best-of-10 robust | plain | 1.000 | 0.998 | 94.0% | -0.02 / 0.97 | 0.0% |
| 100 | kgw_d3.0 best-of-10 robust | plain | 1.000 | 1.000 | 100.0% | -0.02 / 0.97 | 0.0% |
| 100 | unwatermarked | z_cv no prompt | 0.779 | 0.284 | 0.0% | +0.06 / 1.24 | 0.0% |
| 100 | kgw_d1.0 | z_cv no prompt | 1.000 | 0.988 | 69.0% | +0.06 / 1.24 | 0.0% |
| 100 | kgw_d2.0 | z_cv no prompt | 1.000 | 1.000 | 100.0% | +0.06 / 1.24 | 0.0% |
| 100 | kgw_d3.0 | z_cv no prompt | 1.000 | 1.000 | 100.0% | +0.06 / 1.24 | 0.0% |
| 100 | kgw_d1.0 best-of-10 robust | z_cv no prompt | 1.000 | 1.000 | 99.0% | +0.06 / 1.24 | 0.0% |
| 100 | kgw_d3.0 best-of-10 robust | z_cv no prompt | 1.000 | 1.000 | 100.0% | +0.06 / 1.24 | 0.0% |
| 100 | unwatermarked | z_cv prompt | 0.283 | 0.156 | 0.0% | +0.05 / 1.32 | 0.0% |
| 100 | kgw_d1.0 | z_cv prompt | 1.000 | 1.000 | 100.0% | +0.05 / 1.32 | 0.0% |
| 100 | kgw_d2.0 | z_cv prompt | 1.000 | 1.000 | 100.0% | +0.05 / 1.32 | 0.0% |
| 100 | kgw_d3.0 | z_cv prompt | 1.000 | 1.000 | 100.0% | +0.05 / 1.32 | 0.0% |
| 100 | kgw_d1.0 best-of-10 robust | z_cv prompt | 1.000 | 1.000 | 100.0% | +0.05 / 1.32 | 0.0% |
| 100 | kgw_d3.0 best-of-10 robust | z_cv prompt | 1.000 | 1.000 | 100.0% | +0.05 / 1.32 | 0.0% |
