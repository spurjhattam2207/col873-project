
## Pooled (author level), clean text, floor 20, 300 draws per N, 200-key permutation null

`AUROC` vs the human sets under the default key; `AUROC vs key null` vs the human pooled z under the random keys; `TPR p<=0.01` = share of sets whose default-key z exceeds that of all but 1% of the random keys (min p = 1/201).

| N | set | stat | AUROC | AUROC vs key null | TPR p<=0.01 | human mean / SD over keys | human FPR p<=0.01 |
|---|---|---|---|---|---|---|---|
| 5 | unwatermarked | plain | 0.614 | 0.489 | 0.0% | -0.01 / 1.00 | 0.0% |
| 5 | kgw_d1.0 | plain | 0.786 | 0.666 | 1.0% | -0.01 / 1.00 | 0.0% |
| 5 | kgw_d2.0 | plain | 0.902 | 0.820 | 13.7% | -0.01 / 1.00 | 0.0% |
| 5 | kgw_d3.0 | plain | 0.972 | 0.936 | 48.0% | -0.01 / 1.00 | 0.0% |
| 5 | kgw_d1.0 best-of-10 robust | plain | 0.898 | 0.804 | 8.0% | -0.01 / 1.00 | 0.0% |
| 5 | kgw_d3.0 best-of-10 robust | plain | 0.997 | 0.986 | 76.3% | -0.01 / 1.00 | 0.0% |
| 5 | unwatermarked | z_cv no prompt | 0.578 | 0.427 | 0.0% | -0.01 / 1.08 | 0.0% |
| 5 | kgw_d1.0 | z_cv no prompt | 0.854 | 0.740 | 5.3% | -0.01 / 1.08 | 0.0% |
| 5 | kgw_d2.0 | z_cv no prompt | 0.961 | 0.914 | 38.0% | -0.01 / 1.08 | 0.0% |
| 5 | kgw_d3.0 | z_cv no prompt | 0.989 | 0.975 | 78.3% | -0.01 / 1.08 | 0.0% |
| 5 | kgw_d1.0 best-of-10 robust | z_cv no prompt | 0.915 | 0.833 | 16.7% | -0.01 / 1.08 | 0.0% |
| 5 | kgw_d3.0 best-of-10 robust | z_cv no prompt | 0.997 | 0.992 | 90.0% | -0.01 / 1.08 | 0.0% |
| 5 | unwatermarked | z_cv prompt | 0.473 | 0.424 | 0.0% | -0.00 / 1.24 | 0.0% |
| 5 | kgw_d1.0 | z_cv prompt | 0.914 | 0.856 | 41.3% | -0.00 / 1.24 | 0.0% |
| 5 | kgw_d2.0 | z_cv prompt | 0.994 | 0.984 | 90.7% | -0.00 / 1.24 | 0.0% |
| 5 | kgw_d3.0 | z_cv prompt | 0.997 | 0.994 | 96.7% | -0.00 / 1.24 | 0.0% |
| 5 | kgw_d1.0 best-of-10 robust | z_cv prompt | 0.948 | 0.901 | 55.0% | -0.00 / 1.24 | 0.0% |
| 5 | kgw_d3.0 best-of-10 robust | z_cv prompt | 1.000 | 0.999 | 98.7% | -0.00 / 1.24 | 0.0% |
| 20 | unwatermarked | plain | 0.692 | 0.405 | 0.0% | -0.01 / 0.98 | 0.0% |
| 20 | kgw_d1.0 | plain | 0.930 | 0.732 | 6.0% | -0.01 / 0.98 | 0.0% |
| 20 | kgw_d2.0 | plain | 0.995 | 0.949 | 45.3% | -0.01 / 0.98 | 0.0% |
| 20 | kgw_d3.0 | plain | 1.000 | 0.998 | 95.0% | -0.01 / 0.98 | 0.0% |
| 20 | kgw_d1.0 best-of-10 robust | plain | 0.992 | 0.917 | 23.0% | -0.01 / 0.98 | 0.0% |
| 20 | kgw_d3.0 best-of-10 robust | plain | 1.000 | 1.000 | 99.7% | -0.01 / 0.98 | 0.0% |
| 20 | unwatermarked | z_cv no prompt | 0.675 | 0.397 | 0.0% | -0.01 / 1.13 | 0.0% |
| 20 | kgw_d1.0 | z_cv no prompt | 0.984 | 0.890 | 20.7% | -0.01 / 1.13 | 0.0% |
| 20 | kgw_d2.0 | z_cv no prompt | 1.000 | 0.996 | 92.0% | -0.01 / 1.13 | 0.0% |
| 20 | kgw_d3.0 | z_cv no prompt | 1.000 | 1.000 | 100.0% | -0.01 / 1.13 | 0.0% |
| 20 | kgw_d1.0 best-of-10 robust | z_cv no prompt | 0.997 | 0.960 | 50.3% | -0.01 / 1.13 | 0.0% |
| 20 | kgw_d3.0 best-of-10 robust | z_cv no prompt | 1.000 | 1.000 | 100.0% | -0.01 / 1.13 | 0.0% |
| 20 | unwatermarked | z_cv prompt | 0.479 | 0.340 | 0.0% | -0.02 / 1.27 | 0.0% |
| 20 | kgw_d1.0 | z_cv prompt | 0.997 | 0.978 | 89.0% | -0.02 / 1.27 | 0.0% |
| 20 | kgw_d2.0 | z_cv prompt | 1.000 | 1.000 | 100.0% | -0.02 / 1.27 | 0.0% |
| 20 | kgw_d3.0 | z_cv prompt | 1.000 | 1.000 | 100.0% | -0.02 / 1.27 | 0.0% |
| 20 | kgw_d1.0 best-of-10 robust | z_cv prompt | 0.999 | 0.988 | 93.7% | -0.02 / 1.27 | 0.0% |
| 20 | kgw_d3.0 best-of-10 robust | z_cv prompt | 1.000 | 1.000 | 100.0% | -0.02 / 1.27 | 0.0% |
| 100 | unwatermarked | plain | 0.869 | 0.435 | 0.0% | -0.04 / 0.96 | 0.0% |
| 100 | kgw_d1.0 | plain | 1.000 | 0.947 | 22.7% | -0.04 / 0.96 | 0.0% |
| 100 | kgw_d2.0 | plain | 1.000 | 1.000 | 100.0% | -0.04 / 0.96 | 0.0% |
| 100 | kgw_d3.0 | plain | 1.000 | 1.000 | 100.0% | -0.04 / 0.96 | 0.0% |
| 100 | kgw_d1.0 best-of-10 robust | plain | 1.000 | 0.999 | 96.7% | -0.04 / 0.96 | 0.0% |
| 100 | kgw_d3.0 best-of-10 robust | plain | 1.000 | 1.000 | 100.0% | -0.04 / 0.96 | 0.0% |
| 100 | unwatermarked | z_cv no prompt | 0.802 | 0.313 | 0.0% | -0.03 / 1.31 | 0.0% |
| 100 | kgw_d1.0 | z_cv no prompt | 1.000 | 0.991 | 82.0% | -0.03 / 1.31 | 0.0% |
| 100 | kgw_d2.0 | z_cv no prompt | 1.000 | 1.000 | 100.0% | -0.03 / 1.31 | 0.0% |
| 100 | kgw_d3.0 | z_cv no prompt | 1.000 | 1.000 | 100.0% | -0.03 / 1.31 | 0.0% |
| 100 | kgw_d1.0 best-of-10 robust | z_cv no prompt | 1.000 | 1.000 | 99.7% | -0.03 / 1.31 | 0.0% |
| 100 | kgw_d3.0 best-of-10 robust | z_cv no prompt | 1.000 | 1.000 | 100.0% | -0.03 / 1.31 | 0.0% |
| 100 | unwatermarked | z_cv prompt | 0.300 | 0.188 | 0.0% | -0.05 / 1.35 | 0.0% |
| 100 | kgw_d1.0 | z_cv prompt | 1.000 | 1.000 | 100.0% | -0.05 / 1.35 | 0.0% |
| 100 | kgw_d2.0 | z_cv prompt | 1.000 | 1.000 | 100.0% | -0.05 / 1.35 | 0.0% |
| 100 | kgw_d3.0 | z_cv prompt | 1.000 | 1.000 | 100.0% | -0.05 / 1.35 | 0.0% |
| 100 | kgw_d1.0 best-of-10 robust | z_cv prompt | 1.000 | 1.000 | 100.0% | -0.05 / 1.35 | 0.0% |
| 100 | kgw_d3.0 best-of-10 robust | z_cv prompt | 1.000 | 1.000 | 100.0% | -0.05 / 1.35 | 0.0% |
