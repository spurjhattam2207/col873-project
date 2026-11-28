# C1: Qwen2.5-Coder-1.5B-Instruct with the chat template (HumanEval, 5 samples per problem, T = 0.2, top-p 0.95, 512 new tokens, KGW gamma 0.5, h = 1, default key)

The user turn asks for the function; the assistant turn is prefilled with a python code fence and the problem prompt, so the model continues the body and the report's completion-only scoring applies unchanged. Output vocabulary of the model: 151936 (the KGW hash is a function of the token id, so the mask covers all 151936 logits). This replaces the base-model Qwen cell flagged in review. AUROC vs human solutions (attacked alike for combo), 95% CI bootstrap over problems (1000 resamples, seed 0); selection picks among the 5 samples: robust = argmax min(clean z, combo z), quality+robust = top 3 of 5 by unbiased mean token log-prob, then robust.

| cell | pass@1 | syntax error rate |
| --- | --- | --- |
| base | 67.9 | 0.1% |
| kgw_d2 | 61.7 | 0.0% |
| kgw_d3 | 52.0 | 0.7% |

## Floor 20

Human FPR at z > 4 (clean human code): 0.0%

| cell | selection | pass@1 | clean AUROC | combo AUROC | clean minus unselected | combo minus unselected |
| --- | --- | --- | --- | --- | --- | --- |
| kgw_d2 | unselected | 61.7 | 0.660 [0.615, 0.708] | 0.529 [0.479, 0.579] |  |  |
| kgw_d2 | robust | 58.5 | 0.708 [0.664, 0.754] | 0.633 [0.582, 0.685] | +0.048 [+0.028, +0.069] | +0.104 [+0.083, +0.126] |
| kgw_d2 | quality+robust | 62.8 | 0.670 [0.621, 0.720] | 0.578 [0.523, 0.631] | +0.010 [-0.006, +0.027] | +0.048 [+0.034, +0.065] |
| kgw_d3 | unselected | 52.0 | 0.748 [0.704, 0.791] | 0.601 [0.551, 0.650] |  |  |
| kgw_d3 | robust | 49.4 | 0.789 [0.740, 0.835] | 0.706 [0.658, 0.754] | +0.040 [+0.017, +0.065] | +0.105 [+0.088, +0.125] |
| kgw_d3 | quality+robust | 56.1 | 0.754 [0.707, 0.802] | 0.663 [0.613, 0.717] | +0.006 [-0.013, +0.022] | +0.062 [+0.045, +0.081] |

## Floor 5

Human FPR at z > 4 (clean human code): 0.0%

| cell | selection | pass@1 | clean AUROC | combo AUROC | clean minus unselected | combo minus unselected |
| --- | --- | --- | --- | --- | --- | --- |
| kgw_d2 | unselected | 61.7 | 0.668 [0.619, 0.717] | 0.540 [0.490, 0.589] |  |  |
| kgw_d2 | robust | 58.5 | 0.720 [0.674, 0.771] | 0.637 [0.583, 0.687] | +0.053 [+0.034, +0.072] | +0.097 [+0.078, +0.118] |
| kgw_d2 | quality+robust | 62.8 | 0.684 [0.634, 0.733] | 0.589 [0.535, 0.640] | +0.016 [-0.000, +0.033] | +0.049 [+0.035, +0.065] |
| kgw_d3 | unselected | 52.0 | 0.759 [0.719, 0.801] | 0.613 [0.565, 0.661] |  |  |
| kgw_d3 | robust | 48.2 | 0.809 [0.767, 0.851] | 0.717 [0.668, 0.767] | +0.050 [+0.028, +0.073] | +0.104 [+0.087, +0.124] |
| kgw_d3 | quality+robust | 56.1 | 0.764 [0.719, 0.810] | 0.670 [0.620, 0.721] | +0.005 [-0.010, +0.021] | +0.058 [+0.042, +0.074] |
