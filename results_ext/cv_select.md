# Selection with the model-aware statistic

Robust pick = argmax over 10 samples of min(z_clean, z_combo), using plain z (as in the report) or z_cv with the function header; each pick is detected with the statistic it was selected with. AUROC vs human, 95% bootstrap over problems; difference paired.


## Floor 20

| cell | stat | pass@1 | clean AUROC | combo AUROC | cv - plain clean | cv - plain combo |
|---|---|---|---|---|---|---|
| kgw_d1.0 | plain | 61.6 | 0.710 | 0.699 |  |  |
| kgw_d1.0 | z_cv prompt | 62.2 | 0.808 | 0.702 | +0.098 [+0.044, +0.151] | +0.003 [-0.047, +0.053] |
| kgw_d2.0 | plain | 54.9 | 0.770 | 0.739 |  |  |
| kgw_d2.0 | z_cv prompt | 55.5 | 0.860 | 0.755 | +0.090 [+0.046, +0.133] | +0.016 [-0.029, +0.061] |
| kgw_d3.0 | plain | 47.6 | 0.817 | 0.759 |  |  |
| kgw_d3.0 | z_cv prompt | 42.7 | 0.859 | 0.769 | +0.042 [+0.008, +0.076] | +0.010 [-0.036, +0.058] |

## Floor 5

| cell | stat | pass@1 | clean AUROC | combo AUROC | cv - plain clean | cv - plain combo |
|---|---|---|---|---|---|---|
| kgw_d1.0 | plain | 61.6 | 0.712 | 0.688 |  |  |
| kgw_d1.0 | z_cv prompt | 62.2 | 0.763 | 0.677 | +0.051 [-0.011, +0.112] | -0.011 [-0.056, +0.039] |
| kgw_d2.0 | plain | 56.1 | 0.778 | 0.731 |  |  |
| kgw_d2.0 | z_cv prompt | 56.1 | 0.863 | 0.734 | +0.085 [+0.040, +0.127] | +0.003 [-0.036, +0.043] |
| kgw_d3.0 | plain | 46.3 | 0.828 | 0.745 |  |  |
| kgw_d3.0 | z_cv prompt | 45.1 | 0.874 | 0.752 | +0.046 [+0.011, +0.081] | +0.007 [-0.035, +0.048] |
