# M4: quality-aware selection on the idea-A heads (4 seeds, 200 steps), HumanEval, OpenCoder-1.5B-Instruct

10 samples per problem per seed. `quality+robust` keeps the top half by the unbiased model's mean token log-probability, then takes the argmax of min(clean z, combo z) (strip, rename, black). Heads are scored with the head-free norm detector (`struct` and `all`); KGW d1 and d2 with their own detector, default key. AUROC vs human solutions (attacked alike for combo); 95% CI by bootstrap over problems (1000 resamples, seed 0).


## Floor 20

| method | detector | selection | pass@1 | clean AUROC | combo AUROC | FPR z>4 clean |
| --- | --- | --- | --- | --- | --- | --- |
| head A_200 | norm:struct | unselected | 64.8 | 0.553 [0.512, 0.592] | 0.548 [0.505, 0.586] | 0.0% |
| head A_200 | norm:struct | robust | 64.6 | 0.641 [0.594, 0.684] | 0.638 [0.589, 0.683] | 0.0% |
| head A_200 | norm:struct | quality+robust | 68.9 | 0.607 [0.561, 0.650] | 0.602 [0.559, 0.646] | 0.0% |
| head A_s2_200 | norm:struct | unselected | 64.6 | 0.544 [0.506, 0.582] | 0.541 [0.498, 0.579] | 0.0% |
| head A_s2_200 | norm:struct | robust | 66.5 | 0.612 [0.572, 0.651] | 0.608 [0.565, 0.648] | 0.0% |
| head A_s2_200 | norm:struct | quality+robust | 66.5 | 0.586 [0.547, 0.626] | 0.587 [0.546, 0.627] | 0.0% |
| head A_s3_200 | norm:struct | unselected | 63.5 | 0.545 [0.507, 0.582] | 0.538 [0.497, 0.576] | 0.0% |
| head A_s3_200 | norm:struct | robust | 64.0 | 0.613 [0.570, 0.657] | 0.603 [0.562, 0.645] | 0.0% |
| head A_s3_200 | norm:struct | quality+robust | 64.6 | 0.590 [0.553, 0.629] | 0.586 [0.546, 0.625] | 0.0% |
| head A_s4_200 | norm:struct | unselected | 63.8 | 0.538 [0.498, 0.575] | 0.532 [0.492, 0.571] | 0.0% |
| head A_s4_200 | norm:struct | robust | 62.2 | 0.613 [0.572, 0.656] | 0.611 [0.568, 0.655] | 0.0% |
| head A_s4_200 | norm:struct | quality+robust | 67.7 | 0.587 [0.544, 0.627] | 0.586 [0.542, 0.629] | 0.0% |
| head A_200 | norm:all | unselected | 64.8 | 0.621 [0.572, 0.664] | 0.574 [0.528, 0.622] | 0.0% |
| head A_200 | norm:all | robust | 65.2 | 0.720 [0.675, 0.762] | 0.697 [0.648, 0.743] | 0.0% |
| head A_200 | norm:all | quality+robust | 67.7 | 0.682 [0.632, 0.724] | 0.664 [0.612, 0.712] | 0.0% |
| head A_s2_200 | norm:all | unselected | 64.6 | 0.597 [0.546, 0.644] | 0.564 [0.517, 0.610] | 0.0% |
| head A_s2_200 | norm:all | robust | 61.6 | 0.701 [0.652, 0.748] | 0.678 [0.631, 0.725] | 0.0% |
| head A_s2_200 | norm:all | quality+robust | 65.2 | 0.651 [0.601, 0.700] | 0.626 [0.578, 0.675] | 0.0% |
| head A_s3_200 | norm:all | unselected | 63.5 | 0.604 [0.554, 0.647] | 0.568 [0.522, 0.615] | 0.0% |
| head A_s3_200 | norm:all | robust | 63.4 | 0.712 [0.663, 0.755] | 0.687 [0.640, 0.733] | 0.0% |
| head A_s3_200 | norm:all | quality+robust | 65.9 | 0.668 [0.619, 0.713] | 0.647 [0.599, 0.696] | 0.0% |
| head A_s4_200 | norm:all | unselected | 63.8 | 0.595 [0.545, 0.640] | 0.557 [0.512, 0.604] | 0.0% |
| head A_s4_200 | norm:all | robust | 61.0 | 0.703 [0.653, 0.750] | 0.679 [0.632, 0.723] | 0.0% |
| head A_s4_200 | norm:all | quality+robust | 65.2 | 0.655 [0.603, 0.701] | 0.626 [0.577, 0.674] | 0.0% |
| kgw_d1.0 | kgw | unselected | 66.3 | 0.627 [0.578, 0.673] | 0.586 [0.543, 0.635] | 0.0% |
| kgw_d1.0 | kgw | robust | 61.6 | 0.710 [0.662, 0.757] | 0.699 [0.657, 0.746] | 0.0% |
| kgw_d1.0 | kgw | quality+robust | 68.3 | 0.669 [0.619, 0.720] | 0.645 [0.599, 0.697] | 0.0% |
| kgw_d2.0 | kgw | unselected | 58.8 | 0.691 [0.643, 0.736] | 0.613 [0.570, 0.661] | 0.0% |
| kgw_d2.0 | kgw | robust | 54.9 | 0.770 [0.724, 0.813] | 0.739 [0.697, 0.784] | 0.0% |
| kgw_d2.0 | kgw | quality+robust | 64.0 | 0.729 [0.678, 0.775] | 0.682 [0.638, 0.732] | 0.0% |

### Four-seed mean and sd, quality+robust, floor 20, and paired differences head minus KGW (per seed, 95% CI)

| detector | KGW baseline | metric | head mean (sd over 4 seeds) | KGW | mean diff (sd over seeds) | per-seed diffs [95% CI] | clears seed spread |
| --- | --- | --- | --- | --- | --- | --- | --- |
| norm:struct | kgw_d1.0 | clean AUROC | 0.593 (0.010) | 0.669 | -0.076 (0.010) | -0.062 [-0.126, +0.003], -0.083 [-0.147, -0.019], -0.078 [-0.141, -0.013], -0.082 [-0.147, -0.014] | no |
| norm:struct | kgw_d1.0 | combo AUROC | 0.590 (0.008) | 0.645 | -0.055 (0.008) | -0.043 [-0.102, +0.016], -0.058 [-0.117, -0.002], -0.059 [-0.120, -0.006], -0.059 [-0.128, -0.001] | no |
| norm:struct | kgw_d2.0 | clean AUROC | 0.593 (0.010) | 0.729 | -0.137 (0.010) | -0.123 [-0.186, -0.057], -0.143 [-0.200, -0.082], -0.139 [-0.202, -0.074], -0.142 [-0.204, -0.076] | no |
| norm:struct | kgw_d2.0 | combo AUROC | 0.590 (0.008) | 0.682 | -0.092 (0.008) | -0.080 [-0.139, -0.020], -0.096 [-0.155, -0.041], -0.096 [-0.157, -0.042], -0.097 [-0.164, -0.035] | no |
| norm:all | kgw_d1.0 | clean AUROC | 0.664 (0.014) | 0.669 | -0.005 (0.014) | +0.013 [-0.060, +0.075], -0.018 [-0.090, +0.047], -0.001 [-0.069, +0.064], -0.014 [-0.089, +0.053] | no |
| norm:all | kgw_d1.0 | combo AUROC | 0.641 (0.018) | 0.645 | -0.004 (0.018) | +0.019 [-0.043, +0.079], -0.019 [-0.083, +0.044], +0.002 [-0.056, +0.059], -0.019 [-0.083, +0.040] | no |
| norm:all | kgw_d2.0 | clean AUROC | 0.664 (0.014) | 0.729 | -0.065 (0.014) | -0.048 [-0.116, +0.020], -0.078 [-0.143, -0.011], -0.061 [-0.126, +0.004], -0.074 [-0.139, -0.010] | no |
| norm:all | kgw_d2.0 | combo AUROC | 0.641 (0.018) | 0.682 | -0.041 (0.018) | -0.018 [-0.077, +0.040], -0.056 [-0.116, +0.007], -0.035 [-0.098, +0.024], -0.056 [-0.117, +0.006] | no |

`clears seed spread` = mean difference more than 2 sd above zero, where sd is over the four seeds.

## Floor 5

| method | detector | selection | pass@1 | clean AUROC | combo AUROC | FPR z>4 clean |
| --- | --- | --- | --- | --- | --- | --- |
| head A_200 | norm:struct | unselected | 64.8 | 0.606 [0.561, 0.649] | 0.588 [0.543, 0.631] | 0.0% |
| head A_200 | norm:struct | robust | 65.9 | 0.711 [0.664, 0.754] | 0.703 [0.655, 0.747] | 0.0% |
| head A_200 | norm:struct | quality+robust | 67.7 | 0.664 [0.615, 0.708] | 0.655 [0.608, 0.699] | 0.0% |
| head A_s2_200 | norm:struct | unselected | 64.6 | 0.581 [0.539, 0.621] | 0.571 [0.525, 0.613] | 0.0% |
| head A_s2_200 | norm:struct | robust | 62.2 | 0.689 [0.645, 0.733] | 0.680 [0.633, 0.725] | 0.0% |
| head A_s2_200 | norm:struct | quality+robust | 65.9 | 0.642 [0.597, 0.686] | 0.640 [0.594, 0.684] | 0.0% |
| head A_s3_200 | norm:struct | unselected | 63.5 | 0.593 [0.550, 0.634] | 0.576 [0.529, 0.618] | 0.0% |
| head A_s3_200 | norm:struct | robust | 63.4 | 0.709 [0.665, 0.751] | 0.696 [0.652, 0.740] | 0.0% |
| head A_s3_200 | norm:struct | quality+robust | 65.9 | 0.657 [0.610, 0.698] | 0.649 [0.602, 0.692] | 0.0% |
| head A_s4_200 | norm:struct | unselected | 63.8 | 0.598 [0.557, 0.636] | 0.589 [0.546, 0.629] | 0.0% |
| head A_s4_200 | norm:struct | robust | 61.0 | 0.720 [0.676, 0.765] | 0.719 [0.671, 0.764] | 0.0% |
| head A_s4_200 | norm:struct | quality+robust | 65.2 | 0.665 [0.621, 0.705] | 0.663 [0.617, 0.706] | 0.0% |
| head A_200 | norm:all | unselected | 64.8 | 0.606 [0.557, 0.650] | 0.553 [0.511, 0.601] | 0.0% |
| head A_200 | norm:all | robust | 63.4 | 0.713 [0.663, 0.757] | 0.678 [0.631, 0.725] | 0.0% |
| head A_200 | norm:all | quality+robust | 67.1 | 0.654 [0.602, 0.700] | 0.630 [0.577, 0.680] | 0.0% |
| head A_s2_200 | norm:all | unselected | 64.6 | 0.584 [0.535, 0.633] | 0.540 [0.496, 0.587] | 0.0% |
| head A_s2_200 | norm:all | robust | 61.6 | 0.691 [0.642, 0.738] | 0.662 [0.617, 0.709] | 0.0% |
| head A_s2_200 | norm:all | quality+robust | 65.2 | 0.637 [0.587, 0.687] | 0.605 [0.558, 0.655] | 0.0% |
| head A_s3_200 | norm:all | unselected | 63.5 | 0.596 [0.547, 0.644] | 0.546 [0.502, 0.593] | 0.0% |
| head A_s3_200 | norm:all | robust | 64.0 | 0.712 [0.665, 0.758] | 0.679 [0.633, 0.730] | 0.0% |
| head A_s3_200 | norm:all | quality+robust | 65.9 | 0.656 [0.604, 0.703] | 0.624 [0.575, 0.675] | 0.0% |
| head A_s4_200 | norm:all | unselected | 63.8 | 0.583 [0.534, 0.629] | 0.540 [0.497, 0.584] | 0.0% |
| head A_s4_200 | norm:all | robust | 61.0 | 0.697 [0.645, 0.744] | 0.670 [0.624, 0.719] | 0.0% |
| head A_s4_200 | norm:all | quality+robust | 65.2 | 0.643 [0.594, 0.690] | 0.611 [0.563, 0.660] | 0.0% |
| kgw_d1.0 | kgw | unselected | 66.3 | 0.625 [0.578, 0.668] | 0.572 [0.531, 0.617] | 0.0% |
| kgw_d1.0 | kgw | robust | 61.6 | 0.712 [0.665, 0.757] | 0.688 [0.646, 0.731] | 0.0% |
| kgw_d1.0 | kgw | quality+robust | 68.3 | 0.665 [0.617, 0.711] | 0.630 [0.583, 0.677] | 0.0% |
| kgw_d2.0 | kgw | unselected | 58.8 | 0.693 [0.648, 0.735] | 0.603 [0.562, 0.649] | 0.0% |
| kgw_d2.0 | kgw | robust | 56.1 | 0.778 [0.737, 0.820] | 0.731 [0.690, 0.775] | 0.0% |
| kgw_d2.0 | kgw | quality+robust | 63.4 | 0.736 [0.689, 0.779] | 0.676 [0.632, 0.722] | 0.0% |

### Four-seed mean and sd, quality+robust, floor 5, and paired differences head minus KGW (per seed, 95% CI)

| detector | KGW baseline | metric | head mean (sd over 4 seeds) | KGW | mean diff (sd over seeds) | per-seed diffs [95% CI] | clears seed spread |
| --- | --- | --- | --- | --- | --- | --- | --- |
| norm:struct | kgw_d1.0 | clean AUROC | 0.657 (0.011) | 0.665 | -0.008 (0.011) | -0.001 [-0.068, +0.062], -0.023 [-0.088, +0.042], -0.008 [-0.073, +0.057], -0.000 [-0.064, +0.069] | no |
| norm:struct | kgw_d1.0 | combo AUROC | 0.652 (0.010) | 0.630 | +0.022 (0.010) | +0.025 [-0.037, +0.083], +0.010 [-0.050, +0.072], +0.019 [-0.041, +0.078], +0.033 [-0.029, +0.096] | yes |
| norm:struct | kgw_d2.0 | clean AUROC | 0.657 (0.011) | 0.736 | -0.079 (0.011) | -0.072 [-0.132, -0.010], -0.094 [-0.153, -0.031], -0.079 [-0.139, -0.017], -0.071 [-0.131, -0.006] | no |
| norm:struct | kgw_d2.0 | combo AUROC | 0.652 (0.010) | 0.676 | -0.024 (0.010) | -0.021 [-0.076, +0.037], -0.035 [-0.092, +0.020], -0.027 [-0.083, +0.030], -0.013 [-0.066, +0.050] | no |
| norm:all | kgw_d1.0 | clean AUROC | 0.648 (0.009) | 0.665 | -0.017 (0.009) | -0.011 [-0.080, +0.052], -0.028 [-0.094, +0.038], -0.009 [-0.073, +0.058], -0.022 [-0.089, +0.045] | no |
| norm:all | kgw_d1.0 | combo AUROC | 0.617 (0.011) | 0.630 | -0.013 (0.011) | -0.000 [-0.059, +0.057], -0.025 [-0.083, +0.035], -0.006 [-0.060, +0.053], -0.019 [-0.076, +0.040] | no |
| norm:all | kgw_d2.0 | clean AUROC | 0.648 (0.009) | 0.736 | -0.088 (0.009) | -0.082 [-0.140, -0.019], -0.099 [-0.159, -0.034], -0.080 [-0.139, -0.020], -0.093 [-0.154, -0.029] | no |
| norm:all | kgw_d2.0 | combo AUROC | 0.617 (0.011) | 0.676 | -0.058 (0.011) | -0.046 [-0.102, +0.012], -0.071 [-0.127, -0.012], -0.052 [-0.107, +0.004], -0.065 [-0.122, -0.008] | no |

`clears seed spread` = mean difference more than 2 sd above zero, where sd is over the four seeds.
