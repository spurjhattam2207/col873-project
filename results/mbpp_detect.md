# OpenCoder-1.5B-Instruct on MBPP-test: pass@1 and clean detection

Colab generations, n=2, completion-only text, h=1 with dedupe. AUROC of the watermarked cell against human canonical solutions and the base samples; z=0 under the floor. 95% CI over problems (1000 resamples, seed 0).

| cell | pass@1 | syntax err % | detector | floor | AUROC vs human | AUROC vs base |
| --- | --- | --- | --- | --- | --- | --- |
| kgw_d1.0 | 56.9 | 1.6 | kgw | 20 | 0.481 [0.451, 0.511] | 0.590 |
| kgw_d1.0 | 56.9 | 1.6 | kgw | 5 | 0.481 [0.453, 0.509] | 0.583 |
| kgw_d2.0 | 52.5 | 1.5 | kgw | 20 | 0.583 [0.554, 0.613] | 0.685 |
| kgw_d2.0 | 52.5 | 1.5 | kgw | 5 | 0.589 [0.560, 0.617] | 0.683 |
| kgw_d3.0 | 48.5 | 2.7 | kgw | 20 | 0.728 [0.701, 0.755] | 0.808 |
| kgw_d3.0 | 48.5 | 2.7 | kgw | 5 | 0.737 [0.711, 0.763] | 0.811 |
| knorm_d3.0 | 50.4 | 4.9 | norm:struct | 20 | 0.547 [0.524, 0.570] | 0.548 |
| knorm_d3.0 | 50.4 | 4.9 | norm:struct | 5 | 0.644 [0.614, 0.675] | 0.662 |
| knorm_d3.0 | 50.4 | 4.9 | norm:all | 20 | 0.694 [0.669, 0.722] | 0.720 |
| knorm_d3.0 | 50.4 | 4.9 | norm:all | 5 | 0.708 [0.682, 0.734] | 0.734 |

Base pass@1 54.8, syntax errors 4.4%.
