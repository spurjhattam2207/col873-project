# Selection without a watermark (delta = 0) vs KGW d1

OpenCoder-1.5B-Instruct, HumanEval, 10 samples per problem, default key. `base` = unwatermarked samples scored with the KGW detector; selection uses only the samples' own z (no tests). AUROC vs human solutions, 95% bootstrap over problems; human FPR at z > 4; TPR at the 1% FPR threshold of human z.


## Floor 20

Human FPR at z>4: clean 0.0%, combo 0.0%

| set | selection | k | pass@1 | clean AUROC | combo AUROC | TPR@1%FPR clean | TPR@1%FPR combo |
|---|---|---|---|---|---|---|---|
| base (delta 0) | unselected | 10 | 67.0 | 0.554 [0.502, 0.603] | 0.552 [0.513, 0.597] | 4.0% | 1.0% |
| base (delta 0) | max z | 3 | 66.5 | 0.634 [0.583, 0.688] | 0.582 [0.539, 0.630] | 6.7% | 1.8% |
| base (delta 0) | max z | 5 | 67.7 | 0.653 [0.598, 0.706] | 0.597 [0.555, 0.646] | 7.9% | 1.8% |
| base (delta 0) | max z | 10 | 65.9 | 0.682 [0.631, 0.734] | 0.610 [0.565, 0.660] | 10.4% | 1.8% |
| base (delta 0) | robust | 3 | 68.3 | 0.610 [0.561, 0.663] | 0.613 [0.572, 0.664] | 5.5% | 1.8% |
| base (delta 0) | robust | 5 | 66.5 | 0.614 [0.558, 0.664] | 0.639 [0.596, 0.686] | 5.5% | 1.8% |
| base (delta 0) | robust | 10 | 65.2 | 0.634 [0.583, 0.685] | 0.660 [0.616, 0.708] | 5.5% | 1.8% |
| KGW d1 | unselected | 10 | 66.3 | 0.627 [0.578, 0.673] | 0.586 [0.543, 0.635] | 8.4% | 1.0% |
| KGW d1 | max z | 3 | 62.8 | 0.697 [0.647, 0.743] | 0.606 [0.562, 0.657] | 12.8% | 1.2% |
| KGW d1 | max z | 5 | 62.8 | 0.734 [0.689, 0.779] | 0.631 [0.585, 0.679] | 14.6% | 0.6% |
| KGW d1 | max z | 10 | 64.0 | 0.766 [0.725, 0.808] | 0.643 [0.600, 0.693] | 18.9% | 1.2% |
| KGW d1 | robust | 3 | 64.0 | 0.663 [0.610, 0.715] | 0.645 [0.599, 0.694] | 11.0% | 1.2% |
| KGW d1 | robust | 5 | 62.8 | 0.690 [0.638, 0.737] | 0.669 [0.623, 0.719] | 11.6% | 1.2% |
| KGW d1 | robust | 10 | 61.6 | 0.710 [0.662, 0.757] | 0.699 [0.657, 0.746] | 13.4% | 1.8% |

## Floor 5

Human FPR at z>4: clean 0.0%, combo 0.0%

| set | selection | k | pass@1 | clean AUROC | combo AUROC | TPR@1%FPR clean | TPR@1%FPR combo |
|---|---|---|---|---|---|---|---|
| base (delta 0) | unselected | 10 | 67.0 | 0.554 [0.504, 0.602] | 0.541 [0.502, 0.581] | 2.8% | 0.0% |
| base (delta 0) | max z | 3 | 67.1 | 0.629 [0.577, 0.679] | 0.567 [0.521, 0.612] | 4.3% | 0.0% |
| base (delta 0) | max z | 5 | 68.3 | 0.651 [0.602, 0.701] | 0.597 [0.552, 0.640] | 5.5% | 0.0% |
| base (delta 0) | max z | 10 | 65.9 | 0.681 [0.631, 0.729] | 0.608 [0.562, 0.652] | 6.7% | 0.0% |
| base (delta 0) | robust | 3 | 68.9 | 0.607 [0.557, 0.657] | 0.595 [0.550, 0.641] | 3.0% | 0.0% |
| base (delta 0) | robust | 5 | 66.5 | 0.619 [0.568, 0.669] | 0.625 [0.580, 0.671] | 4.3% | 0.0% |
| base (delta 0) | robust | 10 | 65.2 | 0.639 [0.587, 0.686] | 0.648 [0.602, 0.694] | 4.3% | 0.0% |
| KGW d1 | unselected | 10 | 66.3 | 0.625 [0.578, 0.668] | 0.572 [0.531, 0.617] | 5.8% | 0.4% |
| KGW d1 | max z | 3 | 62.8 | 0.697 [0.647, 0.743] | 0.603 [0.558, 0.650] | 8.5% | 0.6% |
| KGW d1 | max z | 5 | 62.2 | 0.732 [0.688, 0.776] | 0.623 [0.577, 0.668] | 9.8% | 0.0% |
| KGW d1 | max z | 10 | 63.4 | 0.767 [0.725, 0.807] | 0.636 [0.592, 0.680] | 12.8% | 0.6% |
| KGW d1 | robust | 3 | 64.0 | 0.664 [0.613, 0.711] | 0.638 [0.595, 0.684] | 6.7% | 0.6% |
| KGW d1 | robust | 5 | 62.2 | 0.692 [0.647, 0.735] | 0.660 [0.614, 0.706] | 7.3% | 0.6% |
| KGW d1 | robust | 10 | 61.6 | 0.712 [0.665, 0.757] | 0.688 [0.646, 0.731] | 7.9% | 1.8% |

## Paired differences (bootstrap over problems, 1000 resamples)

| floor | comparison | pass@1 | clean AUROC | combo AUROC |
|---|---|---|---|---|
| 20 | base robust k=10 - KGW d1 unselected | -1.1 [-5.1, +3.2] | +0.008 [-0.022, +0.037] | +0.074 [+0.051, +0.099] |
| 20 | base robust k=10 - KGW d1 robust k=10 | +3.7 [-1.2, +8.5] | -0.076 [-0.114, -0.040] | -0.039 [-0.066, -0.014] |
| 5 | base robust k=10 - KGW d1 unselected | -1.1 [-5.4, +3.3] | +0.014 [-0.010, +0.040] | +0.076 [+0.051, +0.103] |
| 5 | base robust k=10 - KGW d1 robust k=10 | +3.7 [-1.8, +9.1] | -0.073 [-0.107, -0.041] | -0.040 [-0.065, -0.017] |
