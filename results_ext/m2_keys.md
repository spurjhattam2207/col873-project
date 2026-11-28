# M2 null across keys (HumanEval, OpenCoder-1.5B-Instruct, clean text, floor 20)

For N in [5, 20, 100], 300 draws of N distinct problems, each pooled set scored under the default key and under 200 random keys (same texts). `z_cal` = (z under the default key minus the mean over the random keys) / SD over the random keys, per pooled set. `p` = (1 + number of random keys with z >= the default-key z) / 201.

## Human pooled z across keys

| N | mean over draws and keys | SD over keys (mean of per-set SD) | SD overall | share z>4 over keys | default-key mean | default-key share z>4 | 2.5-97.5% of per-set key mean |
|---|---|---|---|---|---|---|---|
| 5 | -0.01 | 1.00 | 1.00 | 0.00% | -0.46 | 0.00% | [-0.12, +0.12] |
| 20 | -0.01 | 0.98 | 0.99 | 0.00% | -0.92 | 0.00% | [-0.12, +0.10] |
| 100 | -0.04 | 0.96 | 0.96 | 0.00% | -1.07 | 0.00% | [-0.10, +0.03] |

## Calibration with the key-permutation null

AUROC and FPR are against the human pooled sets of the same draws (default key) unless stated. `AUROC vs human under random keys` compares the default-key z of the set with the human pooled z under the 200 random keys (60000 values per N), i.e. against a human null that does not carry the default key's red shift. raw = default-key z with the fixed-key threshold (z > 4); cal = z_cal with the same threshold; perm = empirical p <= 0.01 (human FPR is the share of human sets with p <= 0.01). TPR is at that p <= 0.01.

| N | set | AUROC raw | AUROC cal | AUROC vs human under random keys | FPR raw z>4 | FPR cal z_cal>4 | FPR perm p<=0.01 | TPR perm p<=0.01 | TPR raw z>4 |
|---|---|---|---|---|---|---|---|---|---|
| 5 | OpenCoder unwatermarked | 0.612 | 0.610 | 0.462 | 0.0% | 0.0% | 0.0% | 0.7% | 0.0% |
| 5 | KGW d1 | 0.794 | 0.795 | 0.656 | 0.0% | 0.0% | 0.0% | 2.0% | 0.0% |
| 5 | KGW d1 best-of-10 robust | 0.904 | 0.904 | 0.799 | 0.0% | 0.0% | 0.0% | 5.7% | 0.0% |
| 5 | KGW d2 | 0.906 | 0.908 | 0.816 | 0.0% | 0.0% | 0.0% | 11.3% | 0.3% |
| 5 | KGW d3 | 0.964 | 0.966 | 0.924 | 0.0% | 0.0% | 0.0% | 45.0% | 11.0% |
| 5 | KGW d3 best-of-10 robust | 0.995 | 0.995 | 0.979 | 0.0% | 0.0% | 0.0% | 70.7% | 28.3% |
| 20 | OpenCoder unwatermarked | 0.697 | 0.697 | 0.417 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 20 | KGW d1 | 0.929 | 0.931 | 0.726 | 0.0% | 0.0% | 0.0% | 7.7% | 0.0% |
| 20 | KGW d1 best-of-10 robust | 0.993 | 0.993 | 0.907 | 0.0% | 0.0% | 0.0% | 18.7% | 0.0% |
| 20 | KGW d2 | 0.995 | 0.996 | 0.946 | 0.0% | 0.0% | 0.0% | 42.0% | 2.7% |
| 20 | KGW d3 | 1.000 | 1.000 | 0.997 | 0.0% | 0.0% | 0.0% | 93.3% | 59.3% |
| 20 | KGW d3 best-of-10 robust | 1.000 | 1.000 | 1.000 | 0.0% | 0.0% | 0.0% | 100.0% | 93.7% |
| 100 | OpenCoder unwatermarked | 0.845 | 0.854 | 0.441 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 100 | KGW d1 | 1.000 | 1.000 | 0.945 | 0.0% | 0.0% | 0.0% | 25.0% | 0.0% |
| 100 | KGW d1 best-of-10 robust | 1.000 | 1.000 | 0.999 | 0.0% | 0.0% | 0.0% | 93.7% | 12.3% |
| 100 | KGW d2 | 1.000 | 1.000 | 1.000 | 0.0% | 0.0% | 0.0% | 100.0% | 86.3% |
| 100 | KGW d3 | 1.000 | 1.000 | 1.000 | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% |
| 100 | KGW d3 best-of-10 robust | 1.000 | 1.000 | 1.000 | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% |

## AUROC against human sets under wrong keys (the control that does not depend on the default key)

For each of the 200 random keys the AUROC of a set against the human sets of the same draws, using that key for both. Texts generated with the default key score at chance under another key, so this is the null of the AUROC itself; the default-key AUROC is the value in the table above. For `OpenCoder unwatermarked` no key is special: the spread is what a model-versus-human difference of the pair sets alone produces.

| N | set | default-key AUROC | mean over random keys | 2.5-97.5% over keys | share of keys with AUROC >= default |
|---|---|---|---|---|---|
| 5 | OpenCoder unwatermarked | 0.612 | 0.501 | [0.370, 0.636] | 5.5% |
| 5 | KGW d1 | 0.794 | 0.497 | [0.389, 0.633] | 0.0% |
| 5 | KGW d1 best-of-10 robust | 0.904 | 0.500 | [0.370, 0.640] | 0.0% |
| 5 | KGW d2 | 0.906 | 0.493 | [0.387, 0.624] | 0.0% |
| 5 | KGW d3 | 0.964 | 0.496 | [0.365, 0.642] | 0.0% |
| 5 | KGW d3 best-of-10 robust | 0.995 | 0.494 | [0.332, 0.640] | 0.0% |
| 20 | OpenCoder unwatermarked | 0.697 | 0.501 | [0.294, 0.734] | 7.0% |
| 20 | KGW d1 | 0.929 | 0.497 | [0.269, 0.739] | 0.0% |
| 20 | KGW d1 best-of-10 robust | 0.993 | 0.498 | [0.258, 0.769] | 0.0% |
| 20 | KGW d2 | 0.995 | 0.493 | [0.276, 0.701] | 0.0% |
| 20 | KGW d3 | 1.000 | 0.494 | [0.279, 0.730] | 0.0% |
| 20 | KGW d3 best-of-10 robust | 1.000 | 0.495 | [0.222, 0.764] | 0.0% |
| 100 | OpenCoder unwatermarked | 0.845 | 0.495 | [0.043, 0.968] | 14.0% |
| 100 | KGW d1 | 1.000 | 0.490 | [0.029, 0.974] | 0.0% |
| 100 | KGW d1 best-of-10 robust | 1.000 | 0.501 | [0.008, 0.994] | 0.0% |
| 100 | KGW d2 | 1.000 | 0.491 | [0.032, 0.945] | 0.0% |
| 100 | KGW d3 | 1.000 | 0.493 | [0.066, 0.957] | 0.0% |
| 100 | KGW d3 best-of-10 robust | 1.000 | 0.479 | [0.015, 0.995] | 0.0% |

Rows `OpenCoder unwatermarked` are the negative control: their TPR columns are false positive rates of unwatermarked model text, and AUROC near 0.5 means the pooled test cannot tell it from human code (draws overlap heavily at large N, so values far from 0.5 are expected to come with a wide spread).

