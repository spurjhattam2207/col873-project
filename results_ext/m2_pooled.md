# M2: author-level pooled detection (HumanEval, OpenCoder-1.5B-Instruct, default key)

N functions from N distinct problems pooled into one z-test (green counts and distinct (context, token) pairs summed, repeated pairs counted once). 1000 draws per N for the watermarked set and for the human set (the human solutions of the same N problems). AUROC is over the 1000 watermarked vs 1000 human pooled z; FPR is the share of human sets with z > 4; TPR is at the empirical 1% FPR threshold of the human sets (z-threshold in the last column). `Gauss` = Phi(sqrt(N) Phi^-1(AUROC at N=1)), the prediction if pooling simply adds independent evidence. Caveat: there are only 164 problems, so the sets for N >= 20 overlap heavily and the 1000 draws are far from independent; for N = 100 two draws share about 61 problems on average. The values are point estimates over draws, not bootstrap intervals over problems. For the paraphrase conditions (floor 20) the `chance band` is the 2.5 to 97.5 percentile of AUROC when the watermark label is exchanged at random between each problem's two texts (20 exchanges, 300 draws each): an AUROC inside it is indistinguishable from chance at that N.


## Floor 20

| condition | method | N | AUROC | Gauss | chance band (paraphrase only) | human z mean (sd over draws) | human FPR z>4 | TPR at 1% FPR | threshold | median tokens / distinct pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | KGW d1 unselected | 1 | 0.616 | 0.616 |  | -0.08 (0.73) | 0.0% | 7.6% | 1.65 | 40 / 35 |
| clean | KGW d1 unselected | 2 | 0.662 | 0.661 |  | -0.13 (0.84) | 0.0% | 8.8% | 1.82 | 92 / 70 |
| clean | KGW d1 unselected | 5 | 0.758 | 0.745 |  | -0.41 (0.81) | 0.0% | 9.9% | 1.67 | 254 / 175 |
| clean | KGW d1 unselected | 10 | 0.844 | 0.824 |  | -0.61 (0.80) | 0.0% | 21.0% | 1.45 | 514 / 320 |
| clean | KGW d1 unselected | 20 | 0.926 | 0.906 |  | -0.90 (0.76) | 0.0% | 46.1% | 0.87 | 1070 / 589 |
| clean | KGW d1 unselected | 50 | 0.990 | 0.981 |  | -1.06 (0.68) | 0.0% | 78.8% | 0.68 | 2696 / 1256 |
| clean | KGW d1 unselected | 100 | 1.000 | 0.998 |  | -1.09 (0.53) | 0.0% | 99.7% | 0.08 | 5420 / 2202 |
| clean | KGW d1 best-of-10 robust | 1 | 0.708 | 0.708 |  | -0.05 (0.73) | 0.0% | 12.0% | 1.73 | 43 / 35 |
| clean | KGW d1 best-of-10 robust | 2 | 0.783 | 0.781 |  | -0.16 (0.86) | 0.0% | 11.7% | 1.89 | 94 / 73 |
| clean | KGW d1 best-of-10 robust | 5 | 0.888 | 0.890 |  | -0.37 (0.80) | 0.0% | 33.3% | 1.44 | 255 / 174 |
| clean | KGW d1 best-of-10 robust | 10 | 0.946 | 0.958 |  | -0.65 (0.84) | 0.0% | 47.7% | 1.39 | 551 / 327 |
| clean | KGW d1 best-of-10 robust | 20 | 0.989 | 0.993 |  | -0.85 (0.79) | 0.0% | 81.6% | 0.98 | 1110 / 593 |
| clean | KGW d1 best-of-10 robust | 50 | 1.000 | 1.000 |  | -1.07 (0.69) | 0.0% | 99.8% | 0.51 | 2811 / 1277 |
| clean | KGW d1 best-of-10 robust | 100 | 1.000 | 1.000 |  | -1.09 (0.53) | 0.0% | 100.0% | 0.08 | 5677 / 2220 |
| clean | KGW d1 best-of-10 quality+robust | 1 | 0.670 | 0.670 |  | -0.05 (0.73) | 0.0% | 10.5% | 1.73 | 48 / 38 |
| clean | KGW d1 best-of-10 quality+robust | 2 | 0.740 | 0.733 |  | -0.16 (0.86) | 0.0% | 10.7% | 1.89 | 104 / 77 |
| clean | KGW d1 best-of-10 quality+robust | 5 | 0.831 | 0.837 |  | -0.37 (0.80) | 0.0% | 26.7% | 1.44 | 273 / 181 |
| clean | KGW d1 best-of-10 quality+robust | 10 | 0.909 | 0.918 |  | -0.65 (0.84) | 0.0% | 36.0% | 1.39 | 578 / 338 |
| clean | KGW d1 best-of-10 quality+robust | 20 | 0.974 | 0.975 |  | -0.85 (0.79) | 0.0% | 68.2% | 0.98 | 1184 / 615 |
| clean | KGW d1 best-of-10 quality+robust | 50 | 0.999 | 0.999 |  | -1.07 (0.69) | 0.0% | 99.2% | 0.51 | 2990 / 1330 |
| clean | KGW d1 best-of-10 quality+robust | 100 | 1.000 | 1.000 |  | -1.09 (0.53) | 0.0% | 100.0% | 0.08 | 6015 / 2310 |
| clean | KGW d2 unselected | 1 | 0.692 | 0.692 |  | -0.08 (0.73) | 0.0% | 14.9% | 1.65 | 37 / 30 |
| clean | KGW d2 unselected | 2 | 0.771 | 0.760 |  | -0.13 (0.84) | 0.0% | 16.8% | 1.82 | 84 / 65 |
| clean | KGW d2 unselected | 5 | 0.882 | 0.868 |  | -0.41 (0.81) | 0.0% | 30.9% | 1.67 | 240 / 162 |
| clean | KGW d2 unselected | 10 | 0.960 | 0.943 |  | -0.61 (0.80) | 0.0% | 60.9% | 1.45 | 486 / 304 |
| clean | KGW d2 unselected | 20 | 0.994 | 0.987 |  | -0.90 (0.76) | 0.0% | 91.9% | 0.87 | 1038 / 572 |
| clean | KGW d2 unselected | 50 | 1.000 | 1.000 |  | -1.06 (0.68) | 0.0% | 100.0% | 0.68 | 2632 / 1242 |
| clean | KGW d2 unselected | 100 | 1.000 | 1.000 |  | -1.09 (0.53) | 0.0% | 100.0% | 0.08 | 5247 / 2166 |
| clean | KGW d2 best-of-10 robust | 1 | 0.770 | 0.770 |  | -0.05 (0.73) | 0.0% | 23.4% | 1.73 | 45 / 37 |
| clean | KGW d2 best-of-10 robust | 2 | 0.867 | 0.852 |  | -0.16 (0.86) | 0.0% | 29.0% | 1.89 | 100 / 74 |
| clean | KGW d2 best-of-10 robust | 5 | 0.967 | 0.951 |  | -0.37 (0.80) | 0.0% | 69.8% | 1.44 | 266 / 178 |
| clean | KGW d2 best-of-10 robust | 10 | 0.995 | 0.990 |  | -0.65 (0.84) | 0.0% | 89.2% | 1.39 | 602 / 339 |
| clean | KGW d2 best-of-10 robust | 20 | 1.000 | 1.000 |  | -0.85 (0.79) | 0.0% | 99.9% | 0.98 | 1266 / 634 |
| clean | KGW d2 best-of-10 robust | 50 | 1.000 | 1.000 |  | -1.07 (0.69) | 0.0% | 100.0% | 0.51 | 3248 / 1389 |
| clean | KGW d2 best-of-10 robust | 100 | 1.000 | 1.000 |  | -1.09 (0.53) | 0.0% | 100.0% | 0.08 | 6552 / 2471 |
| clean | KGW d2 best-of-10 quality+robust | 1 | 0.737 | 0.737 |  | -0.05 (0.73) | 0.0% | 19.1% | 1.73 | 47 / 37 |
| clean | KGW d2 best-of-10 quality+robust | 2 | 0.822 | 0.815 |  | -0.16 (0.86) | 0.0% | 20.1% | 1.89 | 102 / 76 |
| clean | KGW d2 best-of-10 quality+robust | 5 | 0.930 | 0.922 |  | -0.37 (0.80) | 0.0% | 52.8% | 1.44 | 276 / 177 |
| clean | KGW d2 best-of-10 quality+robust | 10 | 0.980 | 0.978 |  | -0.65 (0.84) | 0.0% | 72.5% | 1.39 | 640 / 342 |
| clean | KGW d2 best-of-10 quality+robust | 20 | 0.998 | 0.998 |  | -0.85 (0.79) | 0.0% | 96.6% | 0.98 | 1353 / 640 |
| clean | KGW d2 best-of-10 quality+robust | 50 | 1.000 | 1.000 |  | -1.07 (0.69) | 0.0% | 100.0% | 0.51 | 3460 / 1395 |
| clean | KGW d2 best-of-10 quality+robust | 100 | 1.000 | 1.000 |  | -1.09 (0.53) | 0.0% | 100.0% | 0.08 | 6976 / 2462 |
| clean | KGW d3 unselected | 1 | 0.744 | 0.744 |  | -0.08 (0.73) | 0.0% | 26.5% | 1.65 | 33 / 28 |
| clean | KGW d3 unselected | 2 | 0.832 | 0.823 |  | -0.13 (0.84) | 0.0% | 37.6% | 1.82 | 78 / 62 |
| clean | KGW d3 unselected | 5 | 0.962 | 0.929 |  | -0.41 (0.81) | 0.0% | 65.8% | 1.67 | 233 / 159 |
| clean | KGW d3 unselected | 10 | 0.994 | 0.981 |  | -0.61 (0.80) | 0.0% | 91.5% | 1.45 | 478 / 301 |
| clean | KGW d3 unselected | 20 | 1.000 | 0.998 |  | -0.90 (0.76) | 0.0% | 99.8% | 0.87 | 1002 / 564 |
| clean | KGW d3 unselected | 50 | 1.000 | 1.000 |  | -1.06 (0.68) | 0.0% | 100.0% | 0.68 | 2537 / 1234 |
| clean | KGW d3 unselected | 100 | 1.000 | 1.000 |  | -1.09 (0.53) | 0.0% | 100.0% | 0.08 | 5119 / 2178 |
| clean | KGW d3 best-of-10 robust | 1 | 0.812 | 0.812 |  | -0.05 (0.73) | 0.0% | 36.3% | 1.73 | 42 / 35 |
| clean | KGW d3 best-of-10 robust | 2 | 0.916 | 0.895 |  | -0.16 (0.86) | 0.0% | 49.5% | 1.89 | 101 / 77 |
| clean | KGW d3 best-of-10 robust | 5 | 0.993 | 0.976 |  | -0.37 (0.80) | 0.0% | 91.6% | 1.44 | 274 / 186 |
| clean | KGW d3 best-of-10 robust | 10 | 1.000 | 0.997 |  | -0.65 (0.84) | 0.0% | 99.1% | 1.39 | 582 / 358 |
| clean | KGW d3 best-of-10 robust | 20 | 1.000 | 1.000 |  | -0.85 (0.79) | 0.0% | 100.0% | 0.98 | 1192 / 651 |
| clean | KGW d3 best-of-10 robust | 50 | 1.000 | 1.000 |  | -1.07 (0.69) | 0.0% | 100.0% | 0.51 | 3082 / 1422 |
| clean | KGW d3 best-of-10 robust | 100 | 1.000 | 1.000 |  | -1.09 (0.53) | 0.0% | 100.0% | 0.08 | 6195 / 2521 |
| clean | KGW d3 best-of-10 quality+robust | 1 | 0.772 | 0.772 |  | -0.05 (0.73) | 0.0% | 29.1% | 1.73 | 42 / 35 |
| clean | KGW d3 best-of-10 quality+robust | 2 | 0.873 | 0.854 |  | -0.16 (0.86) | 0.0% | 37.9% | 1.89 | 100 / 76 |
| clean | KGW d3 best-of-10 quality+robust | 5 | 0.979 | 0.952 |  | -0.37 (0.80) | 0.0% | 81.6% | 1.44 | 283 / 184 |
| clean | KGW d3 best-of-10 quality+robust | 10 | 0.998 | 0.991 |  | -0.65 (0.84) | 0.0% | 95.6% | 1.39 | 617 / 357 |
| clean | KGW d3 best-of-10 quality+robust | 20 | 1.000 | 1.000 |  | -0.85 (0.79) | 0.0% | 100.0% | 0.98 | 1292 / 662 |
| clean | KGW d3 best-of-10 quality+robust | 50 | 1.000 | 1.000 |  | -1.07 (0.69) | 0.0% | 100.0% | 0.51 | 3285 / 1445 |
| clean | KGW d3 best-of-10 quality+robust | 100 | 1.000 | 1.000 |  | -1.09 (0.53) | 0.0% | 100.0% | 0.08 | 6675 / 2577 |
| clean | KGW-norm struct d3 unselected | 1 | 0.589 | 0.589 |  | -0.09 (0.57) | 0.0% | 1.1% | 2.04 | 42 / 14 |
| clean | KGW-norm struct d3 unselected | 2 | 0.731 | 0.625 |  | -0.42 (0.86) | 0.0% | 7.9% | 1.68 | 92 / 26 |
| clean | KGW-norm struct d3 unselected | 5 | 0.839 | 0.693 |  | -0.79 (0.95) | 0.0% | 14.7% | 1.60 | 245 / 57 |
| clean | KGW-norm struct d3 unselected | 10 | 0.918 | 0.763 |  | -1.07 (0.87) | 0.0% | 37.2% | 0.91 | 508 / 95 |
| clean | KGW-norm struct d3 unselected | 20 | 0.961 | 0.844 |  | -1.24 (0.79) | 0.0% | 48.9% | 0.78 | 1064 / 154 |
| clean | KGW-norm struct d3 unselected | 50 | 0.998 | 0.945 |  | -1.46 (0.69) | 0.0% | 95.0% | 0.11 | 2738 / 272 |
| clean | KGW-norm struct d3 unselected | 100 | 1.000 | 0.988 |  | -1.59 (0.45) | 0.0% | 100.0% | -0.56 | 5435 / 393 |
| clean | KGW-norm struct d3 best-of-10 robust | 1 | 0.690 | 0.690 |  | -0.10 (0.59) | 0.0% | 5.5% | 2.04 | 54 / 16 |
| clean | KGW-norm struct d3 best-of-10 robust | 2 | 0.833 | 0.759 |  | -0.44 (0.94) | 0.0% | 11.6% | 1.96 | 108 / 31 |
| clean | KGW-norm struct d3 best-of-10 robust | 5 | 0.934 | 0.867 |  | -0.83 (0.94) | 0.0% | 36.7% | 1.48 | 287 / 65 |
| clean | KGW-norm struct d3 best-of-10 robust | 10 | 0.977 | 0.942 |  | -1.04 (0.90) | 0.0% | 64.3% | 1.14 | 614 / 109 |
| clean | KGW-norm struct d3 best-of-10 robust | 20 | 0.997 | 0.987 |  | -1.26 (0.79) | 0.0% | 94.6% | 0.48 | 1282 / 175 |
| clean | KGW-norm struct d3 best-of-10 robust | 50 | 1.000 | 1.000 |  | -1.46 (0.66) | 0.0% | 100.0% | 0.00 | 3268 / 308 |
| clean | KGW-norm struct d3 best-of-10 robust | 100 | 1.000 | 1.000 |  | -1.59 (0.47) | 0.0% | 100.0% | -0.53 | 6578 / 446 |
| clean | KGW-norm struct d3 best-of-10 quality+robust | 1 | 0.655 | 0.655 |  | -0.10 (0.59) | 0.0% | 1.6% | 2.04 | 51 / 15 |
| clean | KGW-norm struct d3 best-of-10 quality+robust | 2 | 0.755 | 0.714 |  | -0.44 (0.94) | 0.0% | 6.2% | 1.96 | 108 / 29 |
| clean | KGW-norm struct d3 best-of-10 quality+robust | 5 | 0.869 | 0.814 |  | -0.83 (0.94) | 0.0% | 18.2% | 1.48 | 285 / 62 |
| clean | KGW-norm struct d3 best-of-10 quality+robust | 10 | 0.923 | 0.897 |  | -1.04 (0.90) | 0.0% | 34.5% | 1.14 | 615 / 103 |
| clean | KGW-norm struct d3 best-of-10 quality+robust | 20 | 0.979 | 0.963 |  | -1.26 (0.79) | 0.0% | 73.6% | 0.48 | 1326 / 166 |
| clean | KGW-norm struct d3 best-of-10 quality+robust | 50 | 0.999 | 0.998 |  | -1.46 (0.66) | 0.0% | 98.6% | 0.00 | 3386 / 289 |
| clean | KGW-norm struct d3 best-of-10 quality+robust | 100 | 1.000 | 1.000 |  | -1.59 (0.47) | 0.0% | 100.0% | -0.53 | 6788 / 418 |
| combo | KGW d1 unselected | 1 | 0.573 | 0.573 |  | -0.41 (0.87) | 0.0% | 0.1% | 2.04 | 43 / 36 |
| combo | KGW d1 unselected | 2 | 0.594 | 0.602 |  | -0.58 (0.91) | 0.0% | 2.0% | 1.69 | 96 / 68 |
| combo | KGW d1 unselected | 5 | 0.631 | 0.659 |  | -0.70 (0.79) | 0.0% | 5.7% | 1.09 | 264 / 155 |
| combo | KGW d1 unselected | 10 | 0.699 | 0.719 |  | -0.80 (0.74) | 0.0% | 11.1% | 0.94 | 530 / 270 |
| combo | KGW d1 unselected | 20 | 0.789 | 0.794 |  | -1.00 (0.73) | 0.0% | 20.0% | 0.67 | 1098 / 465 |
| combo | KGW d1 unselected | 50 | 0.952 | 0.903 |  | -1.28 (0.65) | 0.0% | 54.1% | 0.26 | 2773 / 932 |
| combo | KGW d1 unselected | 100 | 0.997 | 0.967 |  | -1.37 (0.51) | 0.0% | 92.9% | -0.10 | 5562 / 1554 |
| combo | KGW d1 best-of-10 robust | 1 | 0.708 | 0.708 |  | -0.43 (0.86) | 0.0% | 1.2% | 2.04 | 45 / 35 |
| combo | KGW d1 best-of-10 robust | 2 | 0.746 | 0.780 |  | -0.57 (0.85) | 0.0% | 8.9% | 1.44 | 100 / 70 |
| combo | KGW d1 best-of-10 robust | 5 | 0.852 | 0.889 |  | -0.71 (0.78) | 0.0% | 28.1% | 1.03 | 267 / 158 |
| combo | KGW d1 best-of-10 robust | 10 | 0.916 | 0.958 |  | -0.81 (0.76) | 0.0% | 42.9% | 0.98 | 566 / 278 |
| combo | KGW d1 best-of-10 robust | 20 | 0.981 | 0.993 |  | -0.97 (0.71) | 0.0% | 78.6% | 0.61 | 1150 / 477 |
| combo | KGW d1 best-of-10 robust | 50 | 0.999 | 1.000 |  | -1.28 (0.65) | 0.0% | 99.2% | 0.33 | 2914 / 947 |
| combo | KGW d1 best-of-10 robust | 100 | 1.000 | 1.000 |  | -1.37 (0.51) | 0.0% | 100.0% | -0.20 | 5883 / 1569 |
| combo | KGW d1 best-of-10 quality+robust | 1 | 0.649 | 0.649 |  | -0.43 (0.86) | 0.0% | 1.2% | 2.04 | 52 / 39 |
| combo | KGW d1 best-of-10 quality+robust | 2 | 0.686 | 0.706 |  | -0.57 (0.85) | 0.0% | 7.0% | 1.44 | 110 / 75 |
| combo | KGW d1 best-of-10 quality+robust | 5 | 0.769 | 0.804 |  | -0.71 (0.78) | 0.0% | 18.0% | 1.03 | 286 / 163 |
| combo | KGW d1 best-of-10 quality+robust | 10 | 0.850 | 0.887 |  | -0.81 (0.76) | 0.0% | 28.4% | 0.98 | 594 / 286 |
| combo | KGW d1 best-of-10 quality+robust | 20 | 0.950 | 0.957 |  | -0.97 (0.71) | 0.0% | 61.6% | 0.61 | 1214 / 493 |
| combo | KGW d1 best-of-10 quality+robust | 50 | 0.999 | 0.997 |  | -1.28 (0.65) | 0.0% | 97.0% | 0.33 | 3074 / 978 |
| combo | KGW d1 best-of-10 quality+robust | 100 | 1.000 | 1.000 |  | -1.37 (0.51) | 0.0% | 100.0% | -0.20 | 6184 / 1634 |
| combo | KGW d2 unselected | 1 | 0.609 | 0.609 |  | -0.41 (0.87) | 0.0% | 0.2% | 2.04 | 38 / 31 |
| combo | KGW d2 unselected | 2 | 0.634 | 0.652 |  | -0.58 (0.91) | 0.0% | 3.0% | 1.69 | 87 / 62 |
| combo | KGW d2 unselected | 5 | 0.677 | 0.731 |  | -0.70 (0.79) | 0.0% | 9.1% | 1.09 | 238 / 142 |
| combo | KGW d2 unselected | 10 | 0.768 | 0.808 |  | -0.80 (0.74) | 0.0% | 16.7% | 0.94 | 488 / 252 |
| combo | KGW d2 unselected | 20 | 0.862 | 0.891 |  | -1.00 (0.73) | 0.0% | 29.6% | 0.67 | 1032 / 449 |
| combo | KGW d2 unselected | 50 | 0.980 | 0.974 |  | -1.28 (0.65) | 0.0% | 76.2% | 0.26 | 2650 / 905 |
| combo | KGW d2 unselected | 100 | 1.000 | 0.997 |  | -1.37 (0.51) | 0.0% | 99.5% | -0.10 | 5254 / 1513 |
| combo | KGW d2 best-of-10 robust | 1 | 0.748 | 0.748 |  | -0.43 (0.86) | 0.0% | 4.6% | 2.04 | 44 / 35 |
| combo | KGW d2 best-of-10 robust | 2 | 0.803 | 0.828 |  | -0.57 (0.85) | 0.0% | 16.1% | 1.44 | 98 / 70 |
| combo | KGW d2 best-of-10 robust | 5 | 0.910 | 0.933 |  | -0.71 (0.78) | 0.0% | 43.1% | 1.03 | 270 / 157 |
| combo | KGW d2 best-of-10 robust | 10 | 0.968 | 0.983 |  | -0.81 (0.76) | 0.0% | 65.0% | 0.98 | 591 / 291 |
| combo | KGW d2 best-of-10 robust | 20 | 0.996 | 0.999 |  | -0.97 (0.71) | 0.0% | 93.9% | 0.61 | 1248 / 520 |
| combo | KGW d2 best-of-10 robust | 50 | 1.000 | 1.000 |  | -1.28 (0.65) | 0.0% | 100.0% | 0.33 | 3193 / 1076 |
| combo | KGW d2 best-of-10 robust | 100 | 1.000 | 1.000 |  | -1.37 (0.51) | 0.0% | 100.0% | -0.20 | 6456 / 1835 |
| combo | KGW d2 best-of-10 quality+robust | 1 | 0.697 | 0.697 |  | -0.43 (0.86) | 0.0% | 3.1% | 2.04 | 45 / 36 |
| combo | KGW d2 best-of-10 quality+robust | 2 | 0.738 | 0.767 |  | -0.57 (0.85) | 0.0% | 10.6% | 1.44 | 101 / 71 |
| combo | KGW d2 best-of-10 quality+robust | 5 | 0.850 | 0.875 |  | -0.71 (0.78) | 0.0% | 26.8% | 1.03 | 277 / 157 |
| combo | KGW d2 best-of-10 quality+robust | 10 | 0.915 | 0.948 |  | -0.81 (0.76) | 0.0% | 40.4% | 0.98 | 613 / 289 |
| combo | KGW d2 best-of-10 quality+robust | 20 | 0.978 | 0.989 |  | -0.97 (0.71) | 0.0% | 76.2% | 0.61 | 1318 / 510 |
| combo | KGW d2 best-of-10 quality+robust | 50 | 0.999 | 1.000 |  | -1.28 (0.65) | 0.0% | 98.5% | 0.33 | 3395 / 1044 |
| combo | KGW d2 best-of-10 quality+robust | 100 | 1.000 | 1.000 |  | -1.37 (0.51) | 0.0% | 100.0% | -0.20 | 6849 / 1768 |
| combo | KGW d3 unselected | 1 | 0.639 | 0.639 |  | -0.41 (0.87) | 0.0% | 1.5% | 2.04 | 35 / 29 |
| combo | KGW d3 unselected | 2 | 0.672 | 0.692 |  | -0.58 (0.91) | 0.0% | 5.2% | 1.69 | 80 / 57 |
| combo | KGW d3 unselected | 5 | 0.738 | 0.787 |  | -0.70 (0.79) | 0.0% | 13.4% | 1.09 | 232 / 138 |
| combo | KGW d3 unselected | 10 | 0.843 | 0.869 |  | -0.80 (0.74) | 0.0% | 27.4% | 0.94 | 465 / 244 |
| combo | KGW d3 unselected | 20 | 0.925 | 0.944 |  | -1.00 (0.73) | 0.0% | 49.0% | 0.67 | 987 / 432 |
| combo | KGW d3 unselected | 50 | 0.992 | 0.994 |  | -1.28 (0.65) | 0.0% | 88.7% | 0.26 | 2474 / 865 |
| combo | KGW d3 unselected | 100 | 1.000 | 1.000 |  | -1.37 (0.51) | 0.0% | 99.6% | -0.10 | 4967 / 1462 |
| combo | KGW d3 best-of-10 robust | 1 | 0.763 | 0.763 |  | -0.43 (0.86) | 0.0% | 8.3% | 2.04 | 41 / 35 |
| combo | KGW d3 best-of-10 robust | 2 | 0.827 | 0.845 |  | -0.57 (0.85) | 0.0% | 20.5% | 1.44 | 97 / 69 |
| combo | KGW d3 best-of-10 robust | 5 | 0.938 | 0.946 |  | -0.71 (0.78) | 0.0% | 56.7% | 1.03 | 261 / 155 |
| combo | KGW d3 best-of-10 robust | 10 | 0.987 | 0.988 |  | -0.81 (0.76) | 0.0% | 82.2% | 0.98 | 553 / 281 |
| combo | KGW d3 best-of-10 robust | 20 | 1.000 | 0.999 |  | -0.97 (0.71) | 0.0% | 99.7% | 0.61 | 1138 / 487 |
| combo | KGW d3 best-of-10 robust | 50 | 1.000 | 1.000 |  | -1.28 (0.65) | 0.0% | 100.0% | 0.33 | 2931 / 996 |
| combo | KGW d3 best-of-10 robust | 100 | 1.000 | 1.000 |  | -1.37 (0.51) | 0.0% | 100.0% | -0.20 | 5926 / 1682 |
| combo | KGW d3 best-of-10 quality+robust | 1 | 0.706 | 0.706 |  | -0.43 (0.86) | 0.0% | 5.5% | 2.04 | 41 / 33 |
| combo | KGW d3 best-of-10 quality+robust | 2 | 0.761 | 0.778 |  | -0.57 (0.85) | 0.0% | 13.9% | 1.44 | 96 / 68 |
| combo | KGW d3 best-of-10 quality+robust | 5 | 0.886 | 0.887 |  | -0.71 (0.78) | 0.0% | 36.6% | 1.03 | 269 / 154 |
| combo | KGW d3 best-of-10 quality+robust | 10 | 0.949 | 0.957 |  | -0.81 (0.76) | 0.0% | 57.1% | 0.98 | 588 / 281 |
| combo | KGW d3 best-of-10 quality+robust | 20 | 0.994 | 0.992 |  | -0.97 (0.71) | 0.0% | 89.7% | 0.61 | 1236 / 494 |
| combo | KGW d3 best-of-10 quality+robust | 50 | 1.000 | 1.000 |  | -1.28 (0.65) | 0.0% | 100.0% | 0.33 | 3144 / 1009 |
| combo | KGW d3 best-of-10 quality+robust | 100 | 1.000 | 1.000 |  | -1.37 (0.51) | 0.0% | 100.0% | -0.20 | 6392 / 1710 |
| combo | KGW-norm struct d3 unselected | 1 | 0.585 | 0.585 |  | -0.10 (0.51) | 0.0% | 2.8% | 1.46 | 46 / 14 |
| combo | KGW-norm struct d3 unselected | 2 | 0.700 | 0.619 |  | -0.46 (0.85) | 0.0% | 7.5% | 1.41 | 102 / 26 |
| combo | KGW-norm struct d3 unselected | 5 | 0.800 | 0.684 |  | -0.87 (0.91) | 0.0% | 12.6% | 1.33 | 269 / 56 |
| combo | KGW-norm struct d3 unselected | 10 | 0.870 | 0.750 |  | -1.16 (0.85) | 0.0% | 22.3% | 0.84 | 554 / 94 |
| combo | KGW-norm struct d3 unselected | 20 | 0.909 | 0.830 |  | -1.34 (0.78) | 0.0% | 21.3% | 0.70 | 1151 / 150 |
| combo | KGW-norm struct d3 unselected | 50 | 0.974 | 0.935 |  | -1.53 (0.67) | 0.0% | 62.7% | 0.00 | 2959 / 261 |
| combo | KGW-norm struct d3 unselected | 100 | 0.999 | 0.984 |  | -1.57 (0.45) | 0.0% | 98.1% | -0.54 | 5890 / 371 |
| combo | KGW-norm struct d3 best-of-10 robust | 1 | 0.682 | 0.682 |  | -0.11 (0.55) | 0.0% | 10.5% | 1.46 | 58 / 16 |
| combo | KGW-norm struct d3 best-of-10 robust | 2 | 0.810 | 0.748 |  | -0.49 (0.92) | 0.0% | 10.4% | 1.73 | 118 / 31 |
| combo | KGW-norm struct d3 best-of-10 robust | 5 | 0.913 | 0.855 |  | -0.92 (0.91) | 0.0% | 30.8% | 1.24 | 313 / 64 |
| combo | KGW-norm struct d3 best-of-10 robust | 10 | 0.958 | 0.932 |  | -1.14 (0.87) | 0.0% | 45.2% | 1.00 | 668 / 107 |
| combo | KGW-norm struct d3 best-of-10 robust | 20 | 0.988 | 0.983 |  | -1.36 (0.79) | 0.0% | 80.7% | 0.40 | 1378 / 170 |
| combo | KGW-norm struct d3 best-of-10 robust | 50 | 1.000 | 1.000 |  | -1.51 (0.63) | 0.0% | 99.1% | -0.06 | 3526 / 294 |
| combo | KGW-norm struct d3 best-of-10 robust | 100 | 1.000 | 1.000 |  | -1.58 (0.47) | 0.0% | 100.0% | -0.49 | 7082 / 422 |
| combo | KGW-norm struct d3 best-of-10 quality+robust | 1 | 0.648 | 0.648 |  | -0.11 (0.55) | 0.0% | 5.9% | 1.46 | 56 / 15 |
| combo | KGW-norm struct d3 best-of-10 quality+robust | 2 | 0.731 | 0.705 |  | -0.49 (0.92) | 0.0% | 6.7% | 1.73 | 117 / 29 |
| combo | KGW-norm struct d3 best-of-10 quality+robust | 5 | 0.848 | 0.802 |  | -0.92 (0.91) | 0.0% | 16.6% | 1.24 | 312 / 61 |
| combo | KGW-norm struct d3 best-of-10 quality+robust | 10 | 0.899 | 0.885 |  | -1.14 (0.87) | 0.0% | 23.0% | 1.00 | 670 / 102 |
| combo | KGW-norm struct d3 best-of-10 quality+robust | 20 | 0.954 | 0.955 |  | -1.36 (0.79) | 0.0% | 52.3% | 0.40 | 1442 / 163 |
| combo | KGW-norm struct d3 best-of-10 quality+robust | 50 | 0.993 | 0.996 |  | -1.51 (0.63) | 0.0% | 86.7% | -0.06 | 3654 / 277 |
| combo | KGW-norm struct d3 best-of-10 quality+robust | 100 | 1.000 | 1.000 |  | -1.58 (0.47) | 0.0% | 100.0% | -0.49 | 7344 / 395 |
| paraphrase A | KGW d2 (1 sample) | 1 | 0.523 | 0.523 | [0.48, 0.58] | +0.22 (0.86) | 0.0% | 0.9% | 2.24 | 52 / 42 |
| paraphrase A | KGW d2 (1 sample) | 2 | 0.533 | 0.532 | [0.44, 0.62] | +0.20 (0.94) | 0.0% | 1.6% | 2.34 | 112 / 86 |
| paraphrase A | KGW d2 (1 sample) | 5 | 0.554 | 0.550 | [0.41, 0.66] | +0.18 (0.89) | 0.0% | 1.9% | 2.23 | 292 / 206 |
| paraphrase A | KGW d2 (1 sample) | 10 | 0.541 | 0.571 | [0.37, 0.73] | +0.13 (0.87) | 0.0% | 2.6% | 1.99 | 604 / 387 |
| paraphrase A | KGW d2 (1 sample) | 20 | 0.538 | 0.600 | [0.32, 0.80] | +0.13 (0.81) | 0.0% | 1.2% | 2.12 | 1234 / 712 |
| paraphrase A | KGW d2 (1 sample) | 50 | 0.557 | 0.655 | [0.24, 0.95] | +0.15 (0.72) | 0.0% | 1.7% | 1.77 | 3132 / 1539 |
| paraphrase A | KGW d2 (1 sample) | 100 | 0.612 | 0.714 | [0.08, 1.00] | +0.27 (0.55) | 0.0% | 2.9% | 1.44 | 6275 / 2686 |
| paraphrase A | KGW d3 (1 sample) | 1 | 0.558 | 0.558 | [0.42, 0.56] | +0.22 (0.86) | 0.0% | 2.3% | 2.24 | 56 / 48 |
| paraphrase A | KGW d3 (1 sample) | 2 | 0.596 | 0.582 | [0.43, 0.59] | +0.20 (0.94) | 0.0% | 3.7% | 2.34 | 119 / 92 |
| paraphrase A | KGW d3 (1 sample) | 5 | 0.656 | 0.628 | [0.37, 0.64] | +0.18 (0.89) | 0.0% | 7.2% | 2.23 | 319 / 224 |
| paraphrase A | KGW d3 (1 sample) | 10 | 0.709 | 0.678 | [0.35, 0.68] | +0.13 (0.87) | 0.0% | 11.5% | 1.99 | 669 / 432 |
| paraphrase A | KGW d3 (1 sample) | 20 | 0.783 | 0.743 | [0.26, 0.76] | +0.13 (0.81) | 0.0% | 14.5% | 2.12 | 1352 / 796 |
| paraphrase A | KGW d3 (1 sample) | 50 | 0.915 | 0.849 | [0.14, 0.88] | +0.15 (0.72) | 0.0% | 39.8% | 1.77 | 3412 / 1718 |
| paraphrase A | KGW d3 (1 sample) | 100 | 0.985 | 0.928 | [0.02, 0.98] | +0.27 (0.55) | 0.0% | 83.2% | 1.44 | 6856 / 3023 |
| paraphrase A | KGW-norm struct d3 (1 sample) | 1 | 0.530 | 0.530 | [0.45, 0.54] | -0.18 (0.57) | 0.0% | 2.3% | 1.28 | 52 / 16 |
| paraphrase A | KGW-norm struct d3 (1 sample) | 2 | 0.595 | 0.542 | [0.43, 0.56] | -0.54 (0.92) | 0.0% | 1.6% | 1.79 | 110 / 31 |
| paraphrase A | KGW-norm struct d3 (1 sample) | 5 | 0.648 | 0.566 | [0.41, 0.60] | -0.91 (0.87) | 0.0% | 4.0% | 1.15 | 298 / 65 |
| paraphrase A | KGW-norm struct d3 (1 sample) | 10 | 0.680 | 0.593 | [0.36, 0.67] | -1.08 (0.84) | 0.0% | 3.7% | 0.94 | 618 / 110 |
| paraphrase A | KGW-norm struct d3 (1 sample) | 20 | 0.718 | 0.631 | [0.30, 0.74] | -1.22 (0.73) | 0.0% | 7.6% | 0.42 | 1248 / 173 |
| paraphrase A | KGW-norm struct d3 (1 sample) | 50 | 0.842 | 0.702 | [0.21, 0.88] | -1.27 (0.58) | 0.0% | 20.7% | 0.00 | 3154 / 294 |
| paraphrase A | KGW-norm struct d3 (1 sample) | 100 | 0.973 | 0.773 | [0.06, 0.97] | -1.20 (0.39) | 0.0% | 69.3% | -0.33 | 6332 / 412 |
| paraphrase A | KGW d3 (5 samples, unselected) | 1 | 0.572 | 0.572 | [0.45, 0.53] | +0.22 (0.86) | 0.0% | 2.7% | 2.24 | 55 / 45 |
| paraphrase A | KGW d3 (5 samples, unselected) | 2 | 0.596 | 0.602 | [0.40, 0.55] | +0.22 (0.93) | 0.0% | 5.4% | 2.19 | 119 / 90 |
| paraphrase A | KGW d3 (5 samples, unselected) | 5 | 0.646 | 0.658 | [0.37, 0.56] | +0.17 (0.91) | 0.0% | 7.5% | 2.11 | 320 / 221 |
| paraphrase A | KGW d3 (5 samples, unselected) | 10 | 0.718 | 0.718 | [0.33, 0.56] | +0.13 (0.83) | 0.0% | 13.4% | 2.02 | 657 / 419 |
| paraphrase A | KGW d3 (5 samples, unselected) | 20 | 0.789 | 0.793 | [0.21, 0.57] | +0.06 (0.82) | 0.0% | 17.5% | 1.97 | 1345 / 772 |
| paraphrase A | KGW d3 (5 samples, unselected) | 50 | 0.879 | 0.901 | [0.14, 0.67] | +0.19 (0.71) | 0.0% | 35.4% | 1.86 | 3357 / 1666 |
| paraphrase A | KGW d3 (5 samples, unselected) | 100 | 0.976 | 0.966 | [0.03, 0.82] | +0.29 (0.54) | 0.0% | 80.2% | 1.47 | 6701 / 2892 |
| paraphrase A | KGW-norm struct d3 (5 samples, unselected) | 1 | 0.544 | 0.544 | [0.45, 0.53] | -0.19 (0.57) | 0.0% | 4.2% | 0.86 | 52 / 16 |
| paraphrase A | KGW-norm struct d3 (5 samples, unselected) | 2 | 0.587 | 0.562 | [0.43, 0.54] | -0.52 (0.89) | 0.0% | 1.3% | 1.64 | 116 / 30 |
| paraphrase A | KGW-norm struct d3 (5 samples, unselected) | 5 | 0.647 | 0.597 | [0.39, 0.59] | -0.87 (0.87) | 0.0% | 2.2% | 1.25 | 299 / 64 |
| paraphrase A | KGW-norm struct d3 (5 samples, unselected) | 10 | 0.689 | 0.636 | [0.34, 0.63] | -1.09 (0.82) | 0.0% | 5.2% | 0.86 | 622 / 106 |
| paraphrase A | KGW-norm struct d3 (5 samples, unselected) | 20 | 0.731 | 0.688 | [0.31, 0.67] | -1.25 (0.76) | 0.0% | 5.6% | 0.52 | 1299 / 167 |
| paraphrase A | KGW-norm struct d3 (5 samples, unselected) | 50 | 0.806 | 0.781 | [0.26, 0.75] | -1.27 (0.59) | 0.0% | 13.0% | 0.13 | 3262 / 283 |
| paraphrase A | KGW-norm struct d3 (5 samples, unselected) | 100 | 0.902 | 0.864 | [0.14, 0.90] | -1.21 (0.40) | 0.0% | 43.9% | -0.26 | 6493 / 400 |
| paraphrase A | KGW d2 robust5 pick | 1 | 0.552 | 0.552 | [0.45, 0.55] | +0.22 (0.86) | 0.0% | 0.0% | 2.24 | 59 / 47 |
| paraphrase A | KGW d2 robust5 pick | 2 | 0.580 | 0.573 | [0.45, 0.58] | +0.20 (0.94) | 0.0% | 0.5% | 2.34 | 121 / 92 |
| paraphrase A | KGW d2 robust5 pick | 5 | 0.614 | 0.614 | [0.40, 0.63] | +0.18 (0.89) | 0.0% | 1.7% | 2.23 | 319 / 222 |
| paraphrase A | KGW d2 robust5 pick | 10 | 0.651 | 0.659 | [0.34, 0.67] | +0.13 (0.87) | 0.0% | 4.5% | 1.99 | 666 / 419 |
| paraphrase A | KGW d2 robust5 pick | 20 | 0.709 | 0.719 | [0.27, 0.72] | +0.13 (0.81) | 0.0% | 3.8% | 2.12 | 1353 / 780 |
| paraphrase A | KGW d2 robust5 pick | 50 | 0.831 | 0.821 | [0.17, 0.87] | +0.15 (0.72) | 0.0% | 15.9% | 1.77 | 3437 / 1694 |
| paraphrase A | KGW d2 robust5 pick | 100 | 0.943 | 0.903 | [0.05, 0.97] | +0.27 (0.55) | 0.0% | 53.6% | 1.44 | 6875 / 2992 |
| paraphrase A | KGW d3 robust5 pick | 1 | 0.581 | 0.581 | [0.44, 0.56] | +0.22 (0.86) | 0.0% | 3.1% | 2.24 | 56 / 45 |
| paraphrase A | KGW d3 robust5 pick | 2 | 0.624 | 0.614 | [0.43, 0.58] | +0.20 (0.94) | 0.0% | 4.6% | 2.34 | 126 / 96 |
| paraphrase A | KGW d3 robust5 pick | 5 | 0.690 | 0.677 | [0.37, 0.64] | +0.18 (0.89) | 0.0% | 8.7% | 2.23 | 330 / 226 |
| paraphrase A | KGW d3 robust5 pick | 10 | 0.747 | 0.742 | [0.34, 0.68] | +0.13 (0.87) | 0.0% | 18.0% | 1.99 | 675 / 429 |
| paraphrase A | KGW d3 robust5 pick | 20 | 0.818 | 0.820 | [0.28, 0.73] | +0.13 (0.81) | 0.0% | 17.0% | 2.12 | 1368 / 787 |
| paraphrase A | KGW d3 robust5 pick | 50 | 0.936 | 0.926 | [0.19, 0.85] | +0.15 (0.72) | 0.0% | 48.6% | 1.77 | 3450 / 1685 |
| paraphrase A | KGW d3 robust5 pick | 100 | 0.996 | 0.980 | [0.06, 0.97] | +0.27 (0.55) | 0.0% | 93.9% | 1.44 | 6892 / 2922 |
| paraphrase A | KGW-norm struct d3 robust5 pick | 1 | 0.550 | 0.550 | [0.48, 0.54] | -0.18 (0.57) | 0.0% | 4.5% | 1.28 | 52 / 16 |
| paraphrase A | KGW-norm struct d3 robust5 pick | 2 | 0.633 | 0.571 | [0.44, 0.57] | -0.54 (0.92) | 0.0% | 2.2% | 1.79 | 115 / 31 |
| paraphrase A | KGW-norm struct d3 robust5 pick | 5 | 0.715 | 0.611 | [0.44, 0.60] | -0.91 (0.87) | 0.0% | 6.2% | 1.15 | 307 / 65 |
| paraphrase A | KGW-norm struct d3 robust5 pick | 10 | 0.769 | 0.655 | [0.39, 0.67] | -1.08 (0.84) | 0.0% | 9.4% | 0.94 | 633 / 108 |
| paraphrase A | KGW-norm struct d3 robust5 pick | 20 | 0.846 | 0.713 | [0.33, 0.75] | -1.22 (0.73) | 0.0% | 22.7% | 0.42 | 1282 / 172 |
| paraphrase A | KGW-norm struct d3 robust5 pick | 50 | 0.951 | 0.813 | [0.19, 0.91] | -1.27 (0.58) | 0.0% | 58.6% | 0.00 | 3276 / 296 |
| paraphrase A | KGW-norm struct d3 robust5 pick | 100 | 0.998 | 0.896 | [0.03, 0.99] | -1.20 (0.39) | 0.0% | 96.1% | -0.33 | 6583 / 424 |
| paraphrase B | KGW d3 first | 1 | 0.514 | 0.514 | [0.45, 0.56] | +0.13 (0.82) | 0.0% | 2.4% | 2.09 | 49 / 43 |
| paraphrase B | KGW d3 first | 2 | 0.522 | 0.520 | [0.42, 0.57] | +0.09 (0.92) | 0.0% | 1.0% | 2.24 | 110 / 88 |
| paraphrase B | KGW d3 first | 5 | 0.511 | 0.531 | [0.41, 0.55] | +0.05 (0.90) | 0.0% | 1.7% | 2.08 | 296 / 216 |
| paraphrase B | KGW d3 first | 10 | 0.507 | 0.544 | [0.36, 0.59] | -0.03 (0.86) | 0.0% | 1.3% | 1.92 | 618 / 420 |
| paraphrase B | KGW d3 first | 20 | 0.499 | 0.563 | [0.29, 0.63] | +0.01 (0.84) | 0.0% | 1.4% | 1.91 | 1233 / 770 |
| paraphrase B | KGW d3 first | 50 | 0.510 | 0.599 | [0.15, 0.72] | +0.14 (0.76) | 0.0% | 1.0% | 1.86 | 3134 / 1679 |
| paraphrase B | KGW d3 first | 100 | 0.551 | 0.638 | [0.03, 0.81] | +0.31 (0.59) | 0.0% | 0.5% | 1.69 | 6292 / 2978 |
| paraphrase B | KGW d3 robust5 pick | 1 | 0.548 | 0.548 | [0.46, 0.57] | +0.13 (0.82) | 0.0% | 1.2% | 2.09 | 55 / 46 |
| paraphrase B | KGW d3 robust5 pick | 2 | 0.548 | 0.567 | [0.43, 0.58] | +0.09 (0.92) | 0.0% | 1.0% | 2.24 | 123 / 96 |
| paraphrase B | KGW d3 robust5 pick | 5 | 0.560 | 0.605 | [0.39, 0.61] | +0.05 (0.90) | 0.0% | 3.1% | 2.08 | 315 / 228 |
| paraphrase B | KGW d3 robust5 pick | 10 | 0.570 | 0.647 | [0.35, 0.67] | -0.03 (0.86) | 0.0% | 3.1% | 1.92 | 655 / 433 |
| paraphrase B | KGW d3 robust5 pick | 20 | 0.589 | 0.703 | [0.32, 0.75] | +0.01 (0.84) | 0.0% | 3.7% | 1.91 | 1308 / 795 |
| paraphrase B | KGW d3 robust5 pick | 50 | 0.623 | 0.801 | [0.18, 0.86] | +0.14 (0.76) | 0.0% | 3.8% | 1.86 | 3306 / 1724 |
| paraphrase B | KGW d3 robust5 pick | 100 | 0.738 | 0.884 | [0.05, 0.97] | +0.31 (0.59) | 0.0% | 6.8% | 1.69 | 6633 / 3020 |
| paraphrase B | KGW d3 para5 pick | 1 | 0.525 | 0.525 | [0.45, 0.55] | +0.13 (0.82) | 0.0% | 1.3% | 2.09 | 50 / 42 |
| paraphrase B | KGW d3 para5 pick | 2 | 0.544 | 0.536 | [0.44, 0.58] | +0.09 (0.92) | 0.0% | 1.5% | 2.24 | 118 / 92 |
| paraphrase B | KGW d3 para5 pick | 5 | 0.515 | 0.556 | [0.40, 0.60] | +0.05 (0.90) | 0.0% | 2.8% | 2.08 | 301 / 220 |
| paraphrase B | KGW d3 para5 pick | 10 | 0.533 | 0.579 | [0.33, 0.64] | -0.03 (0.86) | 0.0% | 5.4% | 1.92 | 635 / 427 |
| paraphrase B | KGW d3 para5 pick | 20 | 0.475 | 0.611 | [0.28, 0.68] | +0.01 (0.84) | 0.0% | 4.0% | 1.91 | 1282 / 792 |
| paraphrase B | KGW d3 para5 pick | 50 | 0.429 | 0.673 | [0.13, 0.72] | +0.14 (0.76) | 0.0% | 2.3% | 1.86 | 3236 / 1740 |
| paraphrase B | KGW d3 para5 pick | 100 | 0.359 | 0.736 | [0.04, 0.85] | +0.31 (0.59) | 0.0% | 0.1% | 1.69 | 6474 / 3082 |
| paraphrase B | KGW-norm struct d3 first | 1 | 0.505 | 0.505 | [0.47, 0.53] | -0.16 (0.61) | 0.0% | 0.0% | 1.40 | 49 / 15 |
| paraphrase B | KGW-norm struct d3 first | 2 | 0.589 | 0.507 | [0.43, 0.56] | -0.57 (0.91) | 0.0% | 0.2% | 1.67 | 104 / 29 |
| paraphrase B | KGW-norm struct d3 first | 5 | 0.639 | 0.511 | [0.41, 0.59] | -0.92 (0.85) | 0.0% | 2.3% | 1.13 | 281 / 64 |
| paraphrase B | KGW-norm struct d3 first | 10 | 0.677 | 0.516 | [0.36, 0.65] | -1.03 (0.79) | 0.0% | 4.7% | 0.78 | 575 / 108 |
| paraphrase B | KGW-norm struct d3 first | 20 | 0.699 | 0.523 | [0.32, 0.72] | -1.07 (0.73) | 0.0% | 6.1% | 0.49 | 1160 / 175 |
| paraphrase B | KGW-norm struct d3 first | 50 | 0.652 | 0.536 | [0.21, 0.83] | -1.02 (0.62) | 0.0% | 2.8% | 0.35 | 2910 / 302 |
| paraphrase B | KGW-norm struct d3 first | 100 | 0.556 | 0.551 | [0.12, 0.94] | -0.91 (0.44) | 0.0% | 1.9% | 0.10 | 5852 / 433 |
| paraphrase B | KGW-norm struct d3 robust5 pick | 1 | 0.509 | 0.509 | [0.45, 0.57] | -0.16 (0.61) | 0.0% | 1.0% | 1.40 | 50 / 16 |
| paraphrase B | KGW-norm struct d3 robust5 pick | 2 | 0.566 | 0.512 | [0.44, 0.58] | -0.57 (0.91) | 0.0% | 1.5% | 1.67 | 111 / 30 |
| paraphrase B | KGW-norm struct d3 robust5 pick | 5 | 0.641 | 0.520 | [0.41, 0.63] | -0.92 (0.85) | 0.0% | 2.2% | 1.13 | 295 / 65 |
| paraphrase B | KGW-norm struct d3 robust5 pick | 10 | 0.693 | 0.528 | [0.37, 0.66] | -1.03 (0.79) | 0.0% | 5.2% | 0.78 | 606 / 110 |
| paraphrase B | KGW-norm struct d3 robust5 pick | 20 | 0.729 | 0.539 | [0.34, 0.70] | -1.07 (0.73) | 0.0% | 9.5% | 0.49 | 1228 / 177 |
| paraphrase B | KGW-norm struct d3 robust5 pick | 50 | 0.749 | 0.562 | [0.24, 0.77] | -1.02 (0.62) | 0.0% | 7.2% | 0.35 | 3077 / 305 |
| paraphrase B | KGW-norm struct d3 robust5 pick | 100 | 0.786 | 0.587 | [0.09, 0.94] | -0.91 (0.44) | 0.0% | 8.9% | 0.10 | 6198 / 439 |
| paraphrase B | KGW-norm struct d3 para5 pick | 1 | 0.533 | 0.533 | [0.45, 0.54] | -0.16 (0.61) | 0.0% | 2.3% | 1.40 | 50 / 15 |
| paraphrase B | KGW-norm struct d3 para5 pick | 2 | 0.599 | 0.547 | [0.43, 0.56] | -0.57 (0.91) | 0.0% | 2.6% | 1.67 | 101 / 29 |
| paraphrase B | KGW-norm struct d3 para5 pick | 5 | 0.672 | 0.573 | [0.38, 0.60] | -0.92 (0.85) | 0.0% | 4.4% | 1.13 | 280 / 64 |
| paraphrase B | KGW-norm struct d3 para5 pick | 10 | 0.733 | 0.603 | [0.33, 0.67] | -1.03 (0.79) | 0.0% | 7.9% | 0.78 | 576 / 110 |
| paraphrase B | KGW-norm struct d3 para5 pick | 20 | 0.794 | 0.644 | [0.29, 0.71] | -1.07 (0.73) | 0.0% | 16.8% | 0.49 | 1146 / 174 |
| paraphrase B | KGW-norm struct d3 para5 pick | 50 | 0.879 | 0.720 | [0.18, 0.81] | -1.02 (0.62) | 0.0% | 26.2% | 0.35 | 2946 / 304 |
| paraphrase B | KGW-norm struct d3 para5 pick | 100 | 0.978 | 0.796 | [0.05, 0.93] | -0.91 (0.44) | 0.0% | 65.8% | 0.10 | 5908 / 446 |

## Floor 5

| condition | method | N | AUROC | Gauss | chance band (paraphrase only) | human z mean (sd over draws) | human FPR z>4 | TPR at 1% FPR | threshold | median tokens / distinct pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | KGW d1 unselected | 1 | 0.610 | 0.610 |  | -0.02 (0.87) | 0.0% | 4.1% | 2.04 | 40 / 35 |
| clean | KGW d1 unselected | 2 | 0.664 | 0.653 |  | -0.12 (0.85) | 0.0% | 8.3% | 1.86 | 92 / 70 |
| clean | KGW d1 unselected | 5 | 0.758 | 0.734 |  | -0.41 (0.81) | 0.0% | 9.9% | 1.67 | 254 / 175 |
| clean | KGW d1 unselected | 10 | 0.844 | 0.811 |  | -0.61 (0.80) | 0.0% | 21.0% | 1.45 | 514 / 320 |
| clean | KGW d1 unselected | 20 | 0.926 | 0.894 |  | -0.90 (0.76) | 0.0% | 46.1% | 0.87 | 1070 / 589 |
| clean | KGW d1 unselected | 50 | 0.990 | 0.976 |  | -1.06 (0.68) | 0.0% | 78.8% | 0.68 | 2696 / 1256 |
| clean | KGW d1 unselected | 100 | 1.000 | 0.997 |  | -1.09 (0.53) | 0.0% | 99.7% | 0.08 | 5420 / 2202 |
| clean | KGW d1 best-of-10 robust | 1 | 0.701 | 0.701 |  | +0.02 (0.87) | 0.0% | 5.1% | 2.04 | 42 / 35 |
| clean | KGW d1 best-of-10 robust | 2 | 0.786 | 0.772 |  | -0.15 (0.87) | 0.0% | 12.5% | 1.90 | 92 / 72 |
| clean | KGW d1 best-of-10 robust | 5 | 0.893 | 0.881 |  | -0.37 (0.80) | 0.0% | 35.0% | 1.44 | 250 / 170 |
| clean | KGW d1 best-of-10 robust | 10 | 0.949 | 0.953 |  | -0.65 (0.84) | 0.0% | 50.4% | 1.39 | 532 / 321 |
| clean | KGW d1 best-of-10 robust | 20 | 0.990 | 0.991 |  | -0.85 (0.79) | 0.0% | 83.5% | 0.98 | 1076 / 580 |
| clean | KGW d1 best-of-10 robust | 50 | 1.000 | 1.000 |  | -1.07 (0.69) | 0.0% | 99.8% | 0.51 | 2754 / 1252 |
| clean | KGW d1 best-of-10 robust | 100 | 1.000 | 1.000 |  | -1.09 (0.53) | 0.0% | 100.0% | 0.08 | 5540 / 2170 |
| clean | KGW d1 best-of-10 quality+robust | 1 | 0.658 | 0.658 |  | +0.02 (0.87) | 0.0% | 5.8% | 2.04 | 49 / 38 |
| clean | KGW d1 best-of-10 quality+robust | 2 | 0.736 | 0.717 |  | -0.15 (0.87) | 0.0% | 10.5% | 1.90 | 104 / 77 |
| clean | KGW d1 best-of-10 quality+robust | 5 | 0.830 | 0.818 |  | -0.37 (0.80) | 0.0% | 26.3% | 1.44 | 275 / 181 |
| clean | KGW d1 best-of-10 quality+robust | 10 | 0.908 | 0.900 |  | -0.65 (0.84) | 0.0% | 35.8% | 1.39 | 579 / 338 |
| clean | KGW d1 best-of-10 quality+robust | 20 | 0.974 | 0.965 |  | -0.85 (0.79) | 0.0% | 68.2% | 0.98 | 1186 / 615 |
| clean | KGW d1 best-of-10 quality+robust | 50 | 0.999 | 0.998 |  | -1.07 (0.69) | 0.0% | 99.1% | 0.51 | 2999 / 1334 |
| clean | KGW d1 best-of-10 quality+robust | 100 | 1.000 | 1.000 |  | -1.09 (0.53) | 0.0% | 100.0% | 0.08 | 6031 / 2316 |
| clean | KGW d2 unselected | 1 | 0.691 | 0.691 |  | -0.02 (0.87) | 0.0% | 9.2% | 2.04 | 37 / 30 |
| clean | KGW d2 unselected | 2 | 0.778 | 0.760 |  | -0.12 (0.85) | 0.0% | 15.6% | 1.86 | 84 / 65 |
| clean | KGW d2 unselected | 5 | 0.882 | 0.868 |  | -0.41 (0.81) | 0.0% | 30.9% | 1.67 | 240 / 162 |
| clean | KGW d2 unselected | 10 | 0.960 | 0.943 |  | -0.61 (0.80) | 0.0% | 60.9% | 1.45 | 486 / 304 |
| clean | KGW d2 unselected | 20 | 0.994 | 0.987 |  | -0.90 (0.76) | 0.0% | 91.9% | 0.87 | 1038 / 572 |
| clean | KGW d2 unselected | 50 | 1.000 | 1.000 |  | -1.06 (0.68) | 0.0% | 100.0% | 0.68 | 2632 / 1242 |
| clean | KGW d2 unselected | 100 | 1.000 | 1.000 |  | -1.09 (0.53) | 0.0% | 100.0% | 0.08 | 5247 / 2166 |
| clean | KGW d2 best-of-10 robust | 1 | 0.769 | 0.769 |  | +0.02 (0.87) | 0.0% | 16.9% | 2.04 | 45 / 37 |
| clean | KGW d2 best-of-10 robust | 2 | 0.873 | 0.851 |  | -0.15 (0.87) | 0.0% | 29.1% | 1.90 | 100 / 74 |
| clean | KGW d2 best-of-10 robust | 5 | 0.969 | 0.950 |  | -0.37 (0.80) | 0.0% | 70.5% | 1.44 | 266 / 177 |
| clean | KGW d2 best-of-10 robust | 10 | 0.995 | 0.990 |  | -0.65 (0.84) | 0.0% | 89.4% | 1.39 | 602 / 340 |
| clean | KGW d2 best-of-10 robust | 20 | 1.000 | 0.999 |  | -0.85 (0.79) | 0.0% | 99.8% | 0.98 | 1266 / 635 |
| clean | KGW d2 best-of-10 robust | 50 | 1.000 | 1.000 |  | -1.07 (0.69) | 0.0% | 100.0% | 0.51 | 3251 / 1392 |
| clean | KGW d2 best-of-10 robust | 100 | 1.000 | 1.000 |  | -1.09 (0.53) | 0.0% | 100.0% | 0.08 | 6545 / 2476 |
| clean | KGW d2 best-of-10 quality+robust | 1 | 0.730 | 0.730 |  | +0.02 (0.87) | 0.0% | 12.9% | 2.04 | 47 / 37 |
| clean | KGW d2 best-of-10 quality+robust | 2 | 0.827 | 0.807 |  | -0.15 (0.87) | 0.0% | 20.5% | 1.90 | 102 / 76 |
| clean | KGW d2 best-of-10 quality+robust | 5 | 0.935 | 0.915 |  | -0.37 (0.80) | 0.0% | 53.7% | 1.44 | 276 / 177 |
| clean | KGW d2 best-of-10 quality+robust | 10 | 0.982 | 0.974 |  | -0.65 (0.84) | 0.0% | 74.3% | 1.39 | 640 / 341 |
| clean | KGW d2 best-of-10 quality+robust | 20 | 0.999 | 0.997 |  | -0.85 (0.79) | 0.0% | 97.4% | 0.98 | 1354 / 639 |
| clean | KGW d2 best-of-10 quality+robust | 50 | 1.000 | 1.000 |  | -1.07 (0.69) | 0.0% | 100.0% | 0.51 | 3460 / 1391 |
| clean | KGW d2 best-of-10 quality+robust | 100 | 1.000 | 1.000 |  | -1.09 (0.53) | 0.0% | 100.0% | 0.08 | 6976 / 2453 |
| clean | KGW d3 unselected | 1 | 0.750 | 0.750 |  | -0.02 (0.87) | 0.0% | 17.9% | 2.04 | 33 / 28 |
| clean | KGW d3 unselected | 2 | 0.847 | 0.830 |  | -0.12 (0.85) | 0.0% | 37.1% | 1.86 | 78 / 62 |
| clean | KGW d3 unselected | 5 | 0.962 | 0.935 |  | -0.41 (0.81) | 0.0% | 65.8% | 1.67 | 233 / 159 |
| clean | KGW d3 unselected | 10 | 0.994 | 0.984 |  | -0.61 (0.80) | 0.0% | 91.5% | 1.45 | 478 / 301 |
| clean | KGW d3 unselected | 20 | 1.000 | 0.999 |  | -0.90 (0.76) | 0.0% | 99.8% | 0.87 | 1002 / 564 |
| clean | KGW d3 unselected | 50 | 1.000 | 1.000 |  | -1.06 (0.68) | 0.0% | 100.0% | 0.68 | 2537 / 1234 |
| clean | KGW d3 unselected | 100 | 1.000 | 1.000 |  | -1.09 (0.53) | 0.0% | 100.0% | 0.08 | 5119 / 2178 |
| clean | KGW d3 best-of-10 robust | 1 | 0.818 | 0.818 |  | +0.02 (0.87) | 0.0% | 26.4% | 2.04 | 38 / 32 |
| clean | KGW d3 best-of-10 robust | 2 | 0.924 | 0.901 |  | -0.15 (0.87) | 0.0% | 51.2% | 1.90 | 98 / 76 |
| clean | KGW d3 best-of-10 robust | 5 | 0.993 | 0.979 |  | -0.37 (0.80) | 0.0% | 91.6% | 1.44 | 262 / 178 |
| clean | KGW d3 best-of-10 robust | 10 | 1.000 | 0.998 |  | -0.65 (0.84) | 0.0% | 99.5% | 1.39 | 552 / 344 |
| clean | KGW d3 best-of-10 robust | 20 | 1.000 | 1.000 |  | -0.85 (0.79) | 0.0% | 100.0% | 0.98 | 1138 / 632 |
| clean | KGW d3 best-of-10 robust | 50 | 1.000 | 1.000 |  | -1.07 (0.69) | 0.0% | 100.0% | 0.51 | 2929 / 1375 |
| clean | KGW d3 best-of-10 robust | 100 | 1.000 | 1.000 |  | -1.09 (0.53) | 0.0% | 100.0% | 0.08 | 5908 / 2448 |
| clean | KGW d3 best-of-10 quality+robust | 1 | 0.774 | 0.774 |  | +0.02 (0.87) | 0.0% | 20.5% | 2.04 | 41 / 34 |
| clean | KGW d3 best-of-10 quality+robust | 2 | 0.876 | 0.856 |  | -0.15 (0.87) | 0.0% | 37.1% | 1.90 | 98 / 73 |
| clean | KGW d3 best-of-10 quality+robust | 5 | 0.977 | 0.954 |  | -0.37 (0.80) | 0.0% | 80.1% | 1.44 | 268 / 176 |
| clean | KGW d3 best-of-10 quality+robust | 10 | 0.998 | 0.991 |  | -0.65 (0.84) | 0.0% | 95.3% | 1.39 | 592 / 348 |
| clean | KGW d3 best-of-10 quality+robust | 20 | 1.000 | 1.000 |  | -0.85 (0.79) | 0.0% | 100.0% | 0.98 | 1244 / 641 |
| clean | KGW d3 best-of-10 quality+robust | 50 | 1.000 | 1.000 |  | -1.07 (0.69) | 0.0% | 100.0% | 0.51 | 3153 / 1395 |
| clean | KGW d3 best-of-10 quality+robust | 100 | 1.000 | 1.000 |  | -1.09 (0.53) | 0.0% | 100.0% | 0.08 | 6418 / 2478 |
| clean | KGW-norm struct d3 unselected | 1 | 0.681 | 0.681 |  | -0.35 (0.91) | 0.0% | 1.8% | 2.14 | 42 / 14 |
| clean | KGW-norm struct d3 unselected | 2 | 0.746 | 0.747 |  | -0.51 (0.92) | 0.0% | 8.4% | 1.72 | 92 / 26 |
| clean | KGW-norm struct d3 unselected | 5 | 0.839 | 0.853 |  | -0.79 (0.95) | 0.0% | 14.7% | 1.60 | 245 / 57 |
| clean | KGW-norm struct d3 unselected | 10 | 0.918 | 0.931 |  | -1.07 (0.87) | 0.0% | 37.2% | 0.91 | 508 / 95 |
| clean | KGW-norm struct d3 unselected | 20 | 0.961 | 0.982 |  | -1.24 (0.79) | 0.0% | 48.9% | 0.78 | 1064 / 154 |
| clean | KGW-norm struct d3 unselected | 50 | 0.998 | 1.000 |  | -1.46 (0.69) | 0.0% | 95.0% | 0.11 | 2738 / 272 |
| clean | KGW-norm struct d3 unselected | 100 | 1.000 | 1.000 |  | -1.59 (0.45) | 0.0% | 100.0% | -0.56 | 5435 / 393 |
| clean | KGW-norm struct d3 best-of-10 robust | 1 | 0.811 | 0.811 |  | -0.35 (0.92) | 0.0% | 5.8% | 2.14 | 53 / 15 |
| clean | KGW-norm struct d3 best-of-10 robust | 2 | 0.879 | 0.894 |  | -0.52 (0.99) | 0.0% | 18.1% | 1.96 | 107 / 30 |
| clean | KGW-norm struct d3 best-of-10 robust | 5 | 0.960 | 0.976 |  | -0.83 (0.94) | 0.0% | 50.7% | 1.48 | 285 / 64 |
| clean | KGW-norm struct d3 best-of-10 robust | 10 | 0.988 | 0.997 |  | -1.04 (0.90) | 0.0% | 77.6% | 1.14 | 604 / 108 |
| clean | KGW-norm struct d3 best-of-10 robust | 20 | 0.999 | 1.000 |  | -1.26 (0.79) | 0.0% | 99.0% | 0.48 | 1234 / 174 |
| clean | KGW-norm struct d3 best-of-10 robust | 50 | 1.000 | 1.000 |  | -1.46 (0.66) | 0.0% | 100.0% | 0.00 | 3166 / 306 |
| clean | KGW-norm struct d3 best-of-10 robust | 100 | 1.000 | 1.000 |  | -1.59 (0.47) | 0.0% | 100.0% | -0.53 | 6343 / 446 |
| clean | KGW-norm struct d3 best-of-10 quality+robust | 1 | 0.747 | 0.747 |  | -0.35 (0.92) | 0.0% | 2.4% | 2.14 | 49 / 15 |
| clean | KGW-norm struct d3 best-of-10 quality+robust | 2 | 0.809 | 0.827 |  | -0.52 (0.99) | 0.0% | 9.6% | 1.96 | 102 / 28 |
| clean | KGW-norm struct d3 best-of-10 quality+robust | 5 | 0.913 | 0.932 |  | -0.83 (0.94) | 0.0% | 29.7% | 1.48 | 272 / 60 |
| clean | KGW-norm struct d3 best-of-10 quality+robust | 10 | 0.957 | 0.982 |  | -1.04 (0.90) | 0.0% | 51.6% | 1.14 | 586 / 101 |
| clean | KGW-norm struct d3 best-of-10 quality+robust | 20 | 0.992 | 0.999 |  | -1.26 (0.79) | 0.0% | 88.5% | 0.48 | 1269 / 162 |
| clean | KGW-norm struct d3 best-of-10 quality+robust | 50 | 1.000 | 1.000 |  | -1.46 (0.66) | 0.0% | 99.9% | 0.00 | 3228 / 285 |
| clean | KGW-norm struct d3 best-of-10 quality+robust | 100 | 1.000 | 1.000 |  | -1.59 (0.47) | 0.0% | 100.0% | -0.53 | 6511 / 413 |
| combo | KGW d1 unselected | 1 | 0.555 | 0.555 |  | -0.40 (0.98) | 0.0% | 0.0% | 2.33 | 43 / 36 |
| combo | KGW d1 unselected | 2 | 0.589 | 0.578 |  | -0.57 (0.93) | 0.0% | 1.3% | 1.89 | 96 / 68 |
| combo | KGW d1 unselected | 5 | 0.631 | 0.622 |  | -0.70 (0.79) | 0.0% | 5.7% | 1.09 | 264 / 155 |
| combo | KGW d1 unselected | 10 | 0.699 | 0.670 |  | -0.80 (0.74) | 0.0% | 11.1% | 0.94 | 530 / 270 |
| combo | KGW d1 unselected | 20 | 0.789 | 0.734 |  | -1.00 (0.73) | 0.0% | 20.0% | 0.67 | 1098 / 465 |
| combo | KGW d1 unselected | 50 | 0.952 | 0.838 |  | -1.28 (0.65) | 0.0% | 54.1% | 0.26 | 2773 / 932 |
| combo | KGW d1 unselected | 100 | 0.997 | 0.919 |  | -1.37 (0.51) | 0.0% | 92.9% | -0.10 | 5562 / 1554 |
| combo | KGW d1 best-of-10 robust | 1 | 0.685 | 0.685 |  | -0.41 (0.97) | 0.0% | 1.2% | 2.33 | 45 / 35 |
| combo | KGW d1 best-of-10 robust | 2 | 0.745 | 0.752 |  | -0.56 (0.86) | 0.0% | 7.0% | 1.58 | 97 / 70 |
| combo | KGW d1 best-of-10 robust | 5 | 0.857 | 0.859 |  | -0.71 (0.78) | 0.0% | 29.3% | 1.03 | 264 / 155 |
| combo | KGW d1 best-of-10 robust | 10 | 0.919 | 0.936 |  | -0.81 (0.76) | 0.0% | 43.6% | 0.98 | 557 / 276 |
| combo | KGW d1 best-of-10 robust | 20 | 0.982 | 0.984 |  | -0.97 (0.71) | 0.0% | 80.1% | 0.61 | 1133 / 473 |
| combo | KGW d1 best-of-10 robust | 50 | 1.000 | 1.000 |  | -1.28 (0.65) | 0.0% | 99.5% | 0.33 | 2871 / 936 |
| combo | KGW d1 best-of-10 robust | 100 | 1.000 | 1.000 |  | -1.37 (0.51) | 0.0% | 100.0% | -0.20 | 5792 / 1552 |
| combo | KGW d1 best-of-10 quality+robust | 1 | 0.627 | 0.627 |  | -0.41 (0.97) | 0.0% | 1.2% | 2.33 | 52 / 39 |
| combo | KGW d1 best-of-10 quality+robust | 2 | 0.685 | 0.677 |  | -0.56 (0.86) | 0.0% | 5.4% | 1.58 | 110 / 75 |
| combo | KGW d1 best-of-10 quality+robust | 5 | 0.769 | 0.766 |  | -0.71 (0.78) | 0.0% | 18.2% | 1.03 | 286 / 162 |
| combo | KGW d1 best-of-10 quality+robust | 10 | 0.851 | 0.848 |  | -0.81 (0.76) | 0.0% | 28.9% | 0.98 | 594 / 286 |
| combo | KGW d1 best-of-10 quality+robust | 20 | 0.949 | 0.927 |  | -0.97 (0.71) | 0.0% | 61.0% | 0.61 | 1212 / 492 |
| combo | KGW d1 best-of-10 quality+robust | 50 | 0.999 | 0.989 |  | -1.28 (0.65) | 0.0% | 97.0% | 0.33 | 3070 / 972 |
| combo | KGW d1 best-of-10 quality+robust | 100 | 1.000 | 0.999 |  | -1.37 (0.51) | 0.0% | 100.0% | -0.20 | 6180 / 1627 |
| combo | KGW d2 unselected | 1 | 0.593 | 0.593 |  | -0.40 (0.98) | 0.0% | 0.1% | 2.33 | 38 / 31 |
| combo | KGW d2 unselected | 2 | 0.628 | 0.630 |  | -0.57 (0.93) | 0.0% | 1.7% | 1.89 | 87 / 62 |
| combo | KGW d2 unselected | 5 | 0.677 | 0.700 |  | -0.70 (0.79) | 0.0% | 9.1% | 1.09 | 238 / 142 |
| combo | KGW d2 unselected | 10 | 0.768 | 0.771 |  | -0.80 (0.74) | 0.0% | 16.7% | 0.94 | 488 / 252 |
| combo | KGW d2 unselected | 20 | 0.862 | 0.853 |  | -1.00 (0.73) | 0.0% | 29.6% | 0.67 | 1032 / 449 |
| combo | KGW d2 unselected | 50 | 0.980 | 0.952 |  | -1.28 (0.65) | 0.0% | 76.2% | 0.26 | 2650 / 905 |
| combo | KGW d2 unselected | 100 | 1.000 | 0.991 |  | -1.37 (0.51) | 0.0% | 99.5% | -0.10 | 5254 / 1513 |
| combo | KGW d2 best-of-10 robust | 1 | 0.729 | 0.729 |  | -0.41 (0.97) | 0.0% | 2.5% | 2.33 | 44 / 35 |
| combo | KGW d2 best-of-10 robust | 2 | 0.807 | 0.806 |  | -0.56 (0.86) | 0.0% | 14.1% | 1.58 | 98 / 70 |
| combo | KGW d2 best-of-10 robust | 5 | 0.919 | 0.914 |  | -0.71 (0.78) | 0.0% | 44.9% | 1.03 | 270 / 158 |
| combo | KGW d2 best-of-10 robust | 10 | 0.972 | 0.973 |  | -0.81 (0.76) | 0.0% | 68.0% | 0.98 | 593 / 291 |
| combo | KGW d2 best-of-10 robust | 20 | 0.997 | 0.997 |  | -0.97 (0.71) | 0.0% | 95.1% | 0.61 | 1250 / 521 |
| combo | KGW d2 best-of-10 robust | 50 | 1.000 | 1.000 |  | -1.28 (0.65) | 0.0% | 100.0% | 0.33 | 3190 / 1080 |
| combo | KGW d2 best-of-10 robust | 100 | 1.000 | 1.000 |  | -1.37 (0.51) | 0.0% | 100.0% | -0.20 | 6454 / 1846 |
| combo | KGW d2 best-of-10 quality+robust | 1 | 0.680 | 0.680 |  | -0.41 (0.97) | 0.0% | 2.3% | 2.33 | 45 / 36 |
| combo | KGW d2 best-of-10 quality+robust | 2 | 0.739 | 0.746 |  | -0.56 (0.86) | 0.0% | 8.4% | 1.58 | 100 / 71 |
| combo | KGW d2 best-of-10 quality+robust | 5 | 0.858 | 0.853 |  | -0.71 (0.78) | 0.0% | 28.1% | 1.03 | 278 / 157 |
| combo | KGW d2 best-of-10 quality+robust | 10 | 0.922 | 0.931 |  | -0.81 (0.76) | 0.0% | 41.9% | 0.98 | 613 / 288 |
| combo | KGW d2 best-of-10 quality+robust | 20 | 0.982 | 0.982 |  | -0.97 (0.71) | 0.0% | 79.2% | 0.61 | 1315 / 510 |
| combo | KGW d2 best-of-10 quality+robust | 50 | 1.000 | 1.000 |  | -1.28 (0.65) | 0.0% | 99.3% | 0.33 | 3397 / 1046 |
| combo | KGW d2 best-of-10 quality+robust | 100 | 1.000 | 1.000 |  | -1.37 (0.51) | 0.0% | 100.0% | -0.20 | 6854 / 1768 |
| combo | KGW d3 unselected | 1 | 0.625 | 0.625 |  | -0.40 (0.98) | 0.0% | 1.0% | 2.33 | 35 / 29 |
| combo | KGW d3 unselected | 2 | 0.668 | 0.674 |  | -0.57 (0.93) | 0.0% | 3.4% | 1.89 | 80 / 57 |
| combo | KGW d3 unselected | 5 | 0.738 | 0.762 |  | -0.70 (0.79) | 0.0% | 13.4% | 1.09 | 232 / 138 |
| combo | KGW d3 unselected | 10 | 0.843 | 0.843 |  | -0.80 (0.74) | 0.0% | 27.4% | 0.94 | 465 / 244 |
| combo | KGW d3 unselected | 20 | 0.925 | 0.923 |  | -1.00 (0.73) | 0.0% | 49.0% | 0.67 | 987 / 432 |
| combo | KGW d3 unselected | 50 | 0.992 | 0.988 |  | -1.28 (0.65) | 0.0% | 88.7% | 0.26 | 2474 / 865 |
| combo | KGW d3 unselected | 100 | 1.000 | 0.999 |  | -1.37 (0.51) | 0.0% | 99.6% | -0.10 | 4967 / 1462 |
| combo | KGW d3 best-of-10 robust | 1 | 0.741 | 0.741 |  | -0.41 (0.97) | 0.0% | 5.2% | 2.33 | 39 / 33 |
| combo | KGW d3 best-of-10 robust | 2 | 0.830 | 0.820 |  | -0.56 (0.86) | 0.0% | 19.1% | 1.58 | 92 / 67 |
| combo | KGW d3 best-of-10 robust | 5 | 0.942 | 0.926 |  | -0.71 (0.78) | 0.0% | 58.2% | 1.03 | 252 / 151 |
| combo | KGW d3 best-of-10 robust | 10 | 0.988 | 0.980 |  | -0.81 (0.76) | 0.0% | 83.4% | 0.98 | 528 / 277 |
| combo | KGW d3 best-of-10 robust | 20 | 1.000 | 0.998 |  | -0.97 (0.71) | 0.0% | 99.7% | 0.61 | 1110 / 482 |
| combo | KGW d3 best-of-10 robust | 50 | 1.000 | 1.000 |  | -1.28 (0.65) | 0.0% | 100.0% | 0.33 | 2808 / 988 |
| combo | KGW d3 best-of-10 robust | 100 | 1.000 | 1.000 |  | -1.37 (0.51) | 0.0% | 100.0% | -0.20 | 5724 / 1678 |
| combo | KGW d3 best-of-10 quality+robust | 1 | 0.687 | 0.687 |  | -0.41 (0.97) | 0.0% | 3.2% | 2.33 | 41 / 33 |
| combo | KGW d3 best-of-10 quality+robust | 2 | 0.760 | 0.755 |  | -0.56 (0.86) | 0.0% | 12.7% | 1.58 | 95 / 67 |
| combo | KGW d3 best-of-10 quality+robust | 5 | 0.889 | 0.862 |  | -0.71 (0.78) | 0.0% | 37.4% | 1.03 | 263 / 152 |
| combo | KGW d3 best-of-10 quality+robust | 10 | 0.951 | 0.938 |  | -0.81 (0.76) | 0.0% | 57.4% | 0.98 | 574 / 280 |
| combo | KGW d3 best-of-10 quality+robust | 20 | 0.994 | 0.985 |  | -0.97 (0.71) | 0.0% | 90.4% | 0.61 | 1210 / 490 |
| combo | KGW d3 best-of-10 quality+robust | 50 | 1.000 | 1.000 |  | -1.28 (0.65) | 0.0% | 100.0% | 0.33 | 3088 / 1005 |
| combo | KGW d3 best-of-10 quality+robust | 100 | 1.000 | 1.000 |  | -1.37 (0.51) | 0.0% | 100.0% | -0.20 | 6300 / 1704 |
| combo | KGW-norm struct d3 unselected | 1 | 0.660 | 0.660 |  | -0.39 (0.90) | 0.0% | 2.1% | 1.88 | 46 / 14 |
| combo | KGW-norm struct d3 unselected | 2 | 0.708 | 0.721 |  | -0.55 (0.91) | 0.0% | 7.5% | 1.51 | 102 / 26 |
| combo | KGW-norm struct d3 unselected | 5 | 0.800 | 0.822 |  | -0.87 (0.91) | 0.0% | 12.6% | 1.33 | 269 / 56 |
| combo | KGW-norm struct d3 unselected | 10 | 0.870 | 0.905 |  | -1.16 (0.85) | 0.0% | 22.3% | 0.84 | 554 / 94 |
| combo | KGW-norm struct d3 unselected | 20 | 0.909 | 0.968 |  | -1.34 (0.78) | 0.0% | 21.3% | 0.70 | 1151 / 150 |
| combo | KGW-norm struct d3 unselected | 50 | 0.974 | 0.998 |  | -1.53 (0.67) | 0.0% | 62.7% | 0.00 | 2959 / 261 |
| combo | KGW-norm struct d3 unselected | 100 | 0.999 | 1.000 |  | -1.57 (0.45) | 0.0% | 98.1% | -0.54 | 5890 / 371 |
| combo | KGW-norm struct d3 best-of-10 robust | 1 | 0.797 | 0.797 |  | -0.38 (0.91) | 0.0% | 8.6% | 1.88 | 58 / 15 |
| combo | KGW-norm struct d3 best-of-10 robust | 2 | 0.861 | 0.880 |  | -0.58 (0.95) | 0.0% | 16.6% | 1.73 | 115 / 30 |
| combo | KGW-norm struct d3 best-of-10 robust | 5 | 0.944 | 0.969 |  | -0.92 (0.91) | 0.0% | 44.8% | 1.24 | 308 / 62 |
| combo | KGW-norm struct d3 best-of-10 robust | 10 | 0.977 | 0.996 |  | -1.14 (0.87) | 0.0% | 62.8% | 1.00 | 654 / 105 |
| combo | KGW-norm struct d3 best-of-10 robust | 20 | 0.997 | 1.000 |  | -1.36 (0.79) | 0.0% | 93.0% | 0.40 | 1326 / 169 |
| combo | KGW-norm struct d3 best-of-10 robust | 50 | 1.000 | 1.000 |  | -1.51 (0.63) | 0.0% | 100.0% | -0.06 | 3398 / 293 |
| combo | KGW-norm struct d3 best-of-10 robust | 100 | 1.000 | 1.000 |  | -1.58 (0.47) | 0.0% | 100.0% | -0.49 | 6827 / 421 |
| combo | KGW-norm struct d3 best-of-10 quality+robust | 1 | 0.738 | 0.738 |  | -0.38 (0.91) | 0.0% | 3.9% | 1.88 | 53 / 15 |
| combo | KGW-norm struct d3 best-of-10 quality+robust | 2 | 0.794 | 0.817 |  | -0.58 (0.95) | 0.0% | 10.8% | 1.73 | 111 / 28 |
| combo | KGW-norm struct d3 best-of-10 quality+robust | 5 | 0.898 | 0.923 |  | -0.92 (0.91) | 0.0% | 27.6% | 1.24 | 296 / 60 |
| combo | KGW-norm struct d3 best-of-10 quality+robust | 10 | 0.945 | 0.978 |  | -1.14 (0.87) | 0.0% | 40.0% | 1.00 | 631 / 100 |
| combo | KGW-norm struct d3 best-of-10 quality+robust | 20 | 0.983 | 0.998 |  | -1.36 (0.79) | 0.0% | 75.5% | 0.40 | 1365 / 157 |
| combo | KGW-norm struct d3 best-of-10 quality+robust | 50 | 0.999 | 1.000 |  | -1.51 (0.63) | 0.0% | 98.2% | -0.06 | 3462 / 272 |
| combo | KGW-norm struct d3 best-of-10 quality+robust | 100 | 1.000 | 1.000 |  | -1.58 (0.47) | 0.0% | 100.0% | -0.49 | 6990 / 389 |
| paraphrase A | KGW d2 (1 sample) | 1 | 0.512 | 0.512 |  | +0.27 (0.89) | 0.0% | 0.0% | 2.67 | 52 / 42 |
| paraphrase A | KGW d2 (1 sample) | 2 | 0.532 | 0.517 |  | +0.21 (0.95) | 0.0% | 1.4% | 2.40 | 112 / 86 |
| paraphrase A | KGW d2 (1 sample) | 5 | 0.554 | 0.527 |  | +0.18 (0.89) | 0.0% | 1.9% | 2.23 | 292 / 206 |
| paraphrase A | KGW d2 (1 sample) | 10 | 0.541 | 0.539 |  | +0.13 (0.87) | 0.0% | 2.6% | 1.99 | 604 / 387 |
| paraphrase A | KGW d2 (1 sample) | 20 | 0.538 | 0.555 |  | +0.13 (0.81) | 0.0% | 1.2% | 2.12 | 1234 / 712 |
| paraphrase A | KGW d2 (1 sample) | 50 | 0.557 | 0.586 |  | +0.15 (0.72) | 0.0% | 1.7% | 1.77 | 3132 / 1539 |
| paraphrase A | KGW d2 (1 sample) | 100 | 0.612 | 0.621 |  | +0.27 (0.55) | 0.0% | 2.9% | 1.44 | 6275 / 2686 |
| paraphrase A | KGW d3 (1 sample) | 1 | 0.556 | 0.556 |  | +0.27 (0.89) | 0.0% | 1.0% | 2.67 | 56 / 48 |
| paraphrase A | KGW d3 (1 sample) | 2 | 0.594 | 0.580 |  | +0.21 (0.95) | 0.0% | 3.4% | 2.40 | 119 / 92 |
| paraphrase A | KGW d3 (1 sample) | 5 | 0.656 | 0.624 |  | +0.18 (0.89) | 0.0% | 7.2% | 2.23 | 319 / 224 |
| paraphrase A | KGW d3 (1 sample) | 10 | 0.709 | 0.673 |  | +0.13 (0.87) | 0.0% | 11.5% | 1.99 | 669 / 432 |
| paraphrase A | KGW d3 (1 sample) | 20 | 0.783 | 0.737 |  | +0.13 (0.81) | 0.0% | 14.5% | 2.12 | 1352 / 796 |
| paraphrase A | KGW d3 (1 sample) | 50 | 0.915 | 0.842 |  | +0.15 (0.72) | 0.0% | 39.8% | 1.77 | 3412 / 1718 |
| paraphrase A | KGW d3 (1 sample) | 100 | 0.985 | 0.922 |  | +0.27 (0.55) | 0.0% | 83.2% | 1.44 | 6856 / 3023 |
| paraphrase A | KGW-norm struct d3 (1 sample) | 1 | 0.550 | 0.550 |  | -0.32 (0.97) | 0.0% | 1.4% | 2.11 | 52 / 16 |
| paraphrase A | KGW-norm struct d3 (1 sample) | 2 | 0.592 | 0.571 |  | -0.56 (0.98) | 0.0% | 1.4% | 1.96 | 110 / 31 |
| paraphrase A | KGW-norm struct d3 (1 sample) | 5 | 0.648 | 0.611 |  | -0.91 (0.87) | 0.0% | 4.0% | 1.15 | 298 / 65 |
| paraphrase A | KGW-norm struct d3 (1 sample) | 10 | 0.680 | 0.655 |  | -1.08 (0.84) | 0.0% | 3.7% | 0.94 | 618 / 110 |
| paraphrase A | KGW-norm struct d3 (1 sample) | 20 | 0.718 | 0.714 |  | -1.22 (0.73) | 0.0% | 7.6% | 0.42 | 1248 / 173 |
| paraphrase A | KGW-norm struct d3 (1 sample) | 50 | 0.842 | 0.814 |  | -1.27 (0.58) | 0.0% | 20.7% | 0.00 | 3154 / 294 |
| paraphrase A | KGW-norm struct d3 (1 sample) | 100 | 0.973 | 0.896 |  | -1.20 (0.39) | 0.0% | 69.3% | -0.33 | 6332 / 412 |
| paraphrase A | KGW d3 (5 samples, unselected) | 1 | 0.562 | 0.562 |  | +0.28 (0.90) | 0.0% | 0.8% | 2.67 | 55 / 45 |
| paraphrase A | KGW d3 (5 samples, unselected) | 2 | 0.595 | 0.587 |  | +0.22 (0.93) | 0.0% | 5.1% | 2.22 | 119 / 90 |
| paraphrase A | KGW d3 (5 samples, unselected) | 5 | 0.646 | 0.636 |  | +0.17 (0.91) | 0.0% | 7.5% | 2.11 | 320 / 221 |
| paraphrase A | KGW d3 (5 samples, unselected) | 10 | 0.718 | 0.688 |  | +0.13 (0.83) | 0.0% | 13.4% | 2.02 | 657 / 419 |
| paraphrase A | KGW d3 (5 samples, unselected) | 20 | 0.789 | 0.756 |  | +0.06 (0.82) | 0.0% | 17.5% | 1.97 | 1345 / 772 |
| paraphrase A | KGW d3 (5 samples, unselected) | 50 | 0.879 | 0.863 |  | +0.19 (0.71) | 0.0% | 35.4% | 1.86 | 3357 / 1666 |
| paraphrase A | KGW d3 (5 samples, unselected) | 100 | 0.976 | 0.939 |  | +0.29 (0.54) | 0.0% | 80.2% | 1.47 | 6701 / 2892 |
| paraphrase A | KGW-norm struct d3 (5 samples, unselected) | 1 | 0.556 | 0.556 |  | -0.33 (0.97) | 0.0% | 0.9% | 2.24 | 52 / 16 |
| paraphrase A | KGW-norm struct d3 (5 samples, unselected) | 2 | 0.591 | 0.579 |  | -0.56 (0.94) | 0.0% | 1.3% | 1.77 | 116 / 30 |
| paraphrase A | KGW-norm struct d3 (5 samples, unselected) | 5 | 0.647 | 0.623 |  | -0.87 (0.87) | 0.0% | 2.2% | 1.25 | 299 / 64 |
| paraphrase A | KGW-norm struct d3 (5 samples, unselected) | 10 | 0.689 | 0.671 |  | -1.09 (0.82) | 0.0% | 5.2% | 0.86 | 622 / 106 |
| paraphrase A | KGW-norm struct d3 (5 samples, unselected) | 20 | 0.731 | 0.735 |  | -1.25 (0.76) | 0.0% | 5.6% | 0.52 | 1299 / 167 |
| paraphrase A | KGW-norm struct d3 (5 samples, unselected) | 50 | 0.806 | 0.839 |  | -1.27 (0.59) | 0.0% | 13.0% | 0.13 | 3262 / 283 |
| paraphrase A | KGW-norm struct d3 (5 samples, unselected) | 100 | 0.902 | 0.920 |  | -1.21 (0.40) | 0.0% | 43.9% | -0.26 | 6493 / 400 |
| paraphrase A | KGW d2 robust5 pick | 1 | 0.545 | 0.545 |  | +0.27 (0.89) | 0.0% | 0.0% | 2.67 | 59 / 47 |
| paraphrase A | KGW d2 robust5 pick | 2 | 0.579 | 0.564 |  | +0.21 (0.95) | 0.0% | 0.3% | 2.40 | 121 / 92 |
| paraphrase A | KGW d2 robust5 pick | 5 | 0.614 | 0.600 |  | +0.18 (0.89) | 0.0% | 1.7% | 2.23 | 319 / 222 |
| paraphrase A | KGW d2 robust5 pick | 10 | 0.651 | 0.640 |  | +0.13 (0.87) | 0.0% | 4.5% | 1.99 | 666 / 419 |
| paraphrase A | KGW d2 robust5 pick | 20 | 0.709 | 0.693 |  | +0.13 (0.81) | 0.0% | 3.8% | 2.12 | 1353 / 780 |
| paraphrase A | KGW d2 robust5 pick | 50 | 0.831 | 0.788 |  | +0.15 (0.72) | 0.0% | 15.9% | 1.77 | 3437 / 1694 |
| paraphrase A | KGW d2 robust5 pick | 100 | 0.943 | 0.871 |  | +0.27 (0.55) | 0.0% | 53.6% | 1.44 | 6875 / 2992 |
| paraphrase A | KGW d3 robust5 pick | 1 | 0.575 | 0.575 |  | +0.27 (0.89) | 0.0% | 1.4% | 2.67 | 56 / 45 |
| paraphrase A | KGW d3 robust5 pick | 2 | 0.623 | 0.606 |  | +0.21 (0.95) | 0.0% | 4.3% | 2.40 | 126 / 96 |
| paraphrase A | KGW d3 robust5 pick | 5 | 0.690 | 0.665 |  | +0.18 (0.89) | 0.0% | 8.7% | 2.23 | 330 / 226 |
| paraphrase A | KGW d3 robust5 pick | 10 | 0.747 | 0.726 |  | +0.13 (0.87) | 0.0% | 18.0% | 1.99 | 675 / 429 |
| paraphrase A | KGW d3 robust5 pick | 20 | 0.818 | 0.803 |  | +0.13 (0.81) | 0.0% | 17.0% | 2.12 | 1368 / 787 |
| paraphrase A | KGW d3 robust5 pick | 50 | 0.936 | 0.911 |  | +0.15 (0.72) | 0.0% | 48.6% | 1.77 | 3450 / 1685 |
| paraphrase A | KGW d3 robust5 pick | 100 | 0.996 | 0.971 |  | +0.27 (0.55) | 0.0% | 93.9% | 1.44 | 6892 / 2922 |
| paraphrase A | KGW-norm struct d3 robust5 pick | 1 | 0.588 | 0.588 |  | -0.32 (0.97) | 0.0% | 1.4% | 2.11 | 52 / 16 |
| paraphrase A | KGW-norm struct d3 robust5 pick | 2 | 0.638 | 0.624 |  | -0.56 (0.98) | 0.0% | 1.8% | 1.96 | 115 / 31 |
| paraphrase A | KGW-norm struct d3 robust5 pick | 5 | 0.715 | 0.691 |  | -0.91 (0.87) | 0.0% | 6.2% | 1.15 | 307 / 65 |
| paraphrase A | KGW-norm struct d3 robust5 pick | 10 | 0.769 | 0.760 |  | -1.08 (0.84) | 0.0% | 9.4% | 0.94 | 633 / 108 |
| paraphrase A | KGW-norm struct d3 robust5 pick | 20 | 0.846 | 0.841 |  | -1.22 (0.73) | 0.0% | 22.7% | 0.42 | 1282 / 172 |
| paraphrase A | KGW-norm struct d3 robust5 pick | 50 | 0.951 | 0.943 |  | -1.27 (0.58) | 0.0% | 58.6% | 0.00 | 3276 / 296 |
| paraphrase A | KGW-norm struct d3 robust5 pick | 100 | 0.998 | 0.987 |  | -1.20 (0.39) | 0.0% | 96.1% | -0.33 | 6583 / 424 |
| paraphrase B | KGW d3 first | 1 | 0.511 | 0.511 |  | +0.18 (0.87) | 0.0% | 2.4% | 2.09 | 49 / 43 |
| paraphrase B | KGW d3 first | 2 | 0.522 | 0.515 |  | +0.09 (0.92) | 0.0% | 1.0% | 2.24 | 110 / 88 |
| paraphrase B | KGW d3 first | 5 | 0.511 | 0.524 |  | +0.05 (0.90) | 0.0% | 1.7% | 2.08 | 296 / 216 |
| paraphrase B | KGW d3 first | 10 | 0.507 | 0.534 |  | -0.03 (0.86) | 0.0% | 1.3% | 1.92 | 618 / 420 |
| paraphrase B | KGW d3 first | 20 | 0.499 | 0.549 |  | +0.01 (0.84) | 0.0% | 1.4% | 1.91 | 1233 / 770 |
| paraphrase B | KGW d3 first | 50 | 0.510 | 0.577 |  | +0.14 (0.76) | 0.0% | 1.0% | 1.86 | 3134 / 1679 |
| paraphrase B | KGW d3 first | 100 | 0.551 | 0.608 |  | +0.31 (0.59) | 0.0% | 0.5% | 1.69 | 6292 / 2978 |
| paraphrase B | KGW d3 robust5 pick | 1 | 0.540 | 0.540 |  | +0.18 (0.87) | 0.0% | 1.2% | 2.09 | 55 / 46 |
| paraphrase B | KGW d3 robust5 pick | 2 | 0.548 | 0.557 |  | +0.09 (0.92) | 0.0% | 1.0% | 2.24 | 123 / 96 |
| paraphrase B | KGW d3 robust5 pick | 5 | 0.560 | 0.589 |  | +0.05 (0.90) | 0.0% | 3.1% | 2.08 | 315 / 228 |
| paraphrase B | KGW d3 robust5 pick | 10 | 0.570 | 0.625 |  | -0.03 (0.86) | 0.0% | 3.1% | 1.92 | 655 / 433 |
| paraphrase B | KGW d3 robust5 pick | 20 | 0.589 | 0.674 |  | +0.01 (0.84) | 0.0% | 3.7% | 1.91 | 1308 / 795 |
| paraphrase B | KGW d3 robust5 pick | 50 | 0.623 | 0.762 |  | +0.14 (0.76) | 0.0% | 3.8% | 1.86 | 3306 / 1724 |
| paraphrase B | KGW d3 robust5 pick | 100 | 0.738 | 0.844 |  | +0.31 (0.59) | 0.0% | 6.8% | 1.69 | 6633 / 3020 |
| paraphrase B | KGW d3 para5 pick | 1 | 0.516 | 0.516 |  | +0.18 (0.87) | 0.0% | 1.3% | 2.09 | 50 / 42 |
| paraphrase B | KGW d3 para5 pick | 2 | 0.543 | 0.523 |  | +0.09 (0.92) | 0.0% | 1.5% | 2.24 | 118 / 92 |
| paraphrase B | KGW d3 para5 pick | 5 | 0.515 | 0.536 |  | +0.05 (0.90) | 0.0% | 2.8% | 2.08 | 301 / 220 |
| paraphrase B | KGW d3 para5 pick | 10 | 0.533 | 0.550 |  | -0.03 (0.86) | 0.0% | 5.4% | 1.92 | 635 / 427 |
| paraphrase B | KGW d3 para5 pick | 20 | 0.475 | 0.571 |  | +0.01 (0.84) | 0.0% | 4.0% | 1.91 | 1282 / 792 |
| paraphrase B | KGW d3 para5 pick | 50 | 0.429 | 0.612 |  | +0.14 (0.76) | 0.0% | 2.3% | 1.86 | 3236 / 1740 |
| paraphrase B | KGW d3 para5 pick | 100 | 0.359 | 0.656 |  | +0.31 (0.59) | 0.0% | 0.1% | 1.69 | 6474 / 3082 |
| paraphrase B | KGW-norm struct d3 first | 1 | 0.555 | 0.555 |  | -0.54 (0.93) | 0.0% | 0.3% | 2.06 | 49 / 15 |
| paraphrase B | KGW-norm struct d3 first | 2 | 0.588 | 0.578 |  | -0.67 (0.93) | 0.0% | 0.9% | 1.67 | 104 / 29 |
| paraphrase B | KGW-norm struct d3 first | 5 | 0.639 | 0.622 |  | -0.92 (0.85) | 0.0% | 2.3% | 1.13 | 281 / 64 |
| paraphrase B | KGW-norm struct d3 first | 10 | 0.677 | 0.670 |  | -1.03 (0.79) | 0.0% | 4.7% | 0.78 | 575 / 108 |
| paraphrase B | KGW-norm struct d3 first | 20 | 0.699 | 0.734 |  | -1.07 (0.73) | 0.0% | 6.1% | 0.49 | 1160 / 175 |
| paraphrase B | KGW-norm struct d3 first | 50 | 0.652 | 0.838 |  | -1.02 (0.62) | 0.0% | 2.8% | 0.35 | 2910 / 302 |
| paraphrase B | KGW-norm struct d3 first | 100 | 0.556 | 0.918 |  | -0.91 (0.44) | 0.0% | 1.9% | 0.10 | 5852 / 433 |
| paraphrase B | KGW-norm struct d3 robust5 pick | 1 | 0.548 | 0.548 |  | -0.54 (0.93) | 0.0% | 1.8% | 2.06 | 50 / 16 |
| paraphrase B | KGW-norm struct d3 robust5 pick | 2 | 0.574 | 0.567 |  | -0.67 (0.93) | 0.0% | 2.2% | 1.67 | 111 / 30 |
| paraphrase B | KGW-norm struct d3 robust5 pick | 5 | 0.641 | 0.605 |  | -0.92 (0.85) | 0.0% | 2.2% | 1.13 | 295 / 65 |
| paraphrase B | KGW-norm struct d3 robust5 pick | 10 | 0.693 | 0.647 |  | -1.03 (0.79) | 0.0% | 5.2% | 0.78 | 606 / 110 |
| paraphrase B | KGW-norm struct d3 robust5 pick | 20 | 0.729 | 0.704 |  | -1.07 (0.73) | 0.0% | 9.5% | 0.49 | 1228 / 177 |
| paraphrase B | KGW-norm struct d3 robust5 pick | 50 | 0.749 | 0.801 |  | -1.02 (0.62) | 0.0% | 7.2% | 0.35 | 3077 / 305 |
| paraphrase B | KGW-norm struct d3 robust5 pick | 100 | 0.786 | 0.884 |  | -0.91 (0.44) | 0.0% | 8.9% | 0.10 | 6198 / 439 |
| paraphrase B | KGW-norm struct d3 para5 pick | 1 | 0.567 | 0.567 |  | -0.54 (0.93) | 0.0% | 2.6% | 2.06 | 50 / 15 |
| paraphrase B | KGW-norm struct d3 para5 pick | 2 | 0.601 | 0.594 |  | -0.67 (0.93) | 0.0% | 3.1% | 1.67 | 101 / 29 |
| paraphrase B | KGW-norm struct d3 para5 pick | 5 | 0.672 | 0.646 |  | -0.92 (0.85) | 0.0% | 4.4% | 1.13 | 280 / 64 |
| paraphrase B | KGW-norm struct d3 para5 pick | 10 | 0.733 | 0.702 |  | -1.03 (0.79) | 0.0% | 7.9% | 0.78 | 576 / 110 |
| paraphrase B | KGW-norm struct d3 para5 pick | 20 | 0.794 | 0.774 |  | -1.07 (0.73) | 0.0% | 16.8% | 0.49 | 1146 / 174 |
| paraphrase B | KGW-norm struct d3 para5 pick | 50 | 0.879 | 0.882 |  | -1.02 (0.62) | 0.0% | 26.2% | 0.35 | 2946 / 304 |
| paraphrase B | KGW-norm struct d3 para5 pick | 100 | 0.978 | 0.953 |  | -0.91 (0.44) | 0.0% | 65.8% | 0.10 | 5908 / 446 |
