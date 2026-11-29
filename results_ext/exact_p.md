# Exact binomial p-values vs the z approximation

Nominal z > 4 corresponds to one-sided p <= 3.17e-05. `calls changed` = share of samples flagged by exactly one of the two rules. AUROC by -log p equals AUROC by z up to the ranking across different n; texts below the floor get p = 0.5 (z = 0 in the report's convention). `z-test level at small n`: share of human functions with z above the 1% / 5% one-sided normal quantile against the share with exact p <= 0.01 / 0.05 (the exact test is conservative because the binomial is discrete).


## Floor 20

| detector | set | text | AUROC z | AUROC -log p | flagged z>4 | flagged p<=3.2e-5 | calls changed | human z>2.33 / p<=0.01 | human z>1.645 / p<=0.05 |
|---|---|---|---|---|---|---|---|---|---|
| kgw | kgw_d1.0 | identity | 0.627 | 0.632 | 0.0% | 0.0% | 0.0% |  |  |
| kgw | kgw_d2.0 | identity | 0.691 | 0.702 | 0.0% | 0.0% | 0.0% |  |  |
| kgw | kgw_d3.0 | identity | 0.742 | 0.755 | 1.5% | 1.3% | 0.2% |  |  |
| kgw | human | identity | nan | nan | 0.0% | 0.0% | 0.0% | 0.0% / 0.0% | 1.8% / 0.6% |
| kgw | kgw_d1.0 | combo | 0.586 | 0.586 | 0.0% | 0.0% | 0.0% |  |  |
| kgw | kgw_d2.0 | combo | 0.613 | 0.618 | 0.0% | 0.0% | 0.0% |  |  |
| kgw | kgw_d3.0 | combo | 0.638 | 0.646 | 0.0% | 0.0% | 0.0% |  |  |
| kgw | human | combo | nan | nan | 0.0% | 0.0% | 0.0% | 0.6% / 0.0% | 2.4% / 1.2% |
| norm:struct | knorm_d3.0 | identity | 0.588 | 0.592 | 0.0% | 0.0% | 0.0% |  |  |
| norm:struct | human | identity | nan | nan | 0.0% | 0.0% | 0.0% | 0.6% / 0.6% | 1.8% / 1.2% |
| norm:struct | knorm_d3.0 | combo | 0.583 | 0.590 | 0.0% | 0.0% | 0.0% |  |  |
| norm:struct | human | combo | nan | nan | 0.0% | 0.0% | 0.0% | 0.0% / 0.0% | 0.6% / 0.6% |
| norm:all | knorm_d3.0 | identity | 0.705 | 0.710 | 0.3% | 0.2% | 0.1% |  |  |
| norm:all | human | identity | nan | nan | 0.0% | 0.0% | 0.0% | 0.0% / 0.0% | 3.0% / 1.8% |
| norm:all | knorm_d3.0 | combo | 0.631 | 0.639 | 0.1% | 0.1% | 0.0% |  |  |
| norm:all | human | combo | nan | nan | 0.0% | 0.0% | 0.0% | 0.6% / 0.0% | 2.4% / 2.4% |

## Floor 5

| detector | set | text | AUROC z | AUROC -log p | flagged z>4 | flagged p<=3.2e-5 | calls changed | human z>2.33 / p<=0.01 | human z>1.645 / p<=0.05 |
|---|---|---|---|---|---|---|---|---|---|
| kgw | kgw_d1.0 | identity | 0.625 | 0.627 | 0.0% | 0.0% | 0.0% |  |  |
| kgw | kgw_d2.0 | identity | 0.693 | 0.699 | 0.0% | 0.0% | 0.0% |  |  |
| kgw | kgw_d3.0 | identity | 0.751 | 0.758 | 1.5% | 1.3% | 0.2% |  |  |
| kgw | human | identity | nan | nan | 0.0% | 0.0% | 0.0% | 0.6% / 0.0% | 3.7% / 1.8% |
| kgw | kgw_d1.0 | combo | 0.572 | 0.573 | 0.0% | 0.0% | 0.0% |  |  |
| kgw | kgw_d2.0 | combo | 0.603 | 0.609 | 0.0% | 0.0% | 0.0% |  |  |
| kgw | kgw_d3.0 | combo | 0.630 | 0.638 | 0.0% | 0.0% | 0.0% |  |  |
| kgw | human | combo | nan | nan | 0.0% | 0.0% | 0.0% | 1.2% / 0.0% | 3.7% / 1.8% |
| norm:struct | knorm_d3.0 | identity | 0.680 | 0.683 | 0.0% | 0.0% | 0.0% |  |  |
| norm:struct | human | identity | nan | nan | 0.0% | 0.0% | 0.0% | 0.6% / 0.6% | 2.4% / 1.8% |
| norm:struct | knorm_d3.0 | combo | 0.657 | 0.661 | 0.0% | 0.0% | 0.0% |  |  |
| norm:struct | human | combo | nan | nan | 0.0% | 0.0% | 0.0% | 0.0% / 0.0% | 1.2% / 1.2% |
| norm:all | knorm_d3.0 | identity | 0.717 | 0.718 | 0.3% | 0.2% | 0.1% |  |  |
| norm:all | human | identity | nan | nan | 0.0% | 0.0% | 0.0% | 0.0% / 0.0% | 3.7% / 1.8% |
| norm:all | knorm_d3.0 | combo | 0.625 | 0.631 | 0.1% | 0.1% | 0.0% |  |  |
| norm:all | human | combo | nan | nan | 0.0% | 0.0% | 0.0% | 0.6% / 0.0% | 2.4% / 2.4% |
