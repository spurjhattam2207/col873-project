# M1 variants, floor 5 (AUROC vs human; human FPR at z > 4 in brackets)

| method | condition | plain | EWD, generator, Shannon (primary) | EWD, generator, spike | EWD, proxy codegen-350M, Shannon | EWD, proxy codegen-350M, spike | with prompt (upper bound), Shannon | with prompt (upper bound), spike | released-EWD style: spike, min-shifted, with prompt | spike, min-shifted, no prompt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kgw_d1.0 kgw unselected | identity | 0.625 (0%) | 0.619 (0%) | 0.638 (0%) | 0.572 (0%) | 0.620 (0%) | 0.657 (0%) | 0.647 (0%) | 0.668 (0%) | 0.637 (0%) |
| kgw_d1.0 kgw unselected | combo | 0.572 (0%) | 0.563 (0%) | 0.576 (0%) | 0.524 (0%) | 0.564 (0%) | 0.579 (0%) | 0.584 (0%) | 0.586 (0%) | 0.566 (0%) |
| kgw_d2.0 kgw unselected | identity | 0.693 (0%) | 0.680 (0%) | 0.708 (0%) | 0.645 (0%) | 0.694 (0%) | 0.780 (0%) | 0.728 (0%) | 0.784 (0%) | 0.706 (0%) |
| kgw_d2.0 kgw unselected | combo | 0.603 (0%) | 0.586 (0%) | 0.604 (0%) | 0.557 (0%) | 0.597 (0%) | 0.619 (0%) | 0.618 (0%) | 0.631 (0%) | 0.589 (0%) |
| kgw_d3.0 kgw unselected | identity | 0.751 (0%) | 0.718 (0%) | 0.758 (0%) | 0.697 (0%) | 0.749 (0%) | 0.800 (0%) | 0.774 (0%) | 0.798 (0%) | 0.747 (0%) |
| kgw_d3.0 kgw unselected | combo | 0.630 (0%) | 0.602 (0%) | 0.632 (0%) | 0.584 (0%) | 0.625 (0%) | 0.637 (0%) | 0.646 (0%) | 0.651 (0%) | 0.609 (0%) |
| knorm_d3.0 norm:struct unselected | identity | 0.680 (0%) | 0.697 (0%) | 0.692 (0%) | 0.678 (0%) | 0.687 (0%) | 0.736 (0%) | 0.700 (0%) | 0.742 (0%) | 0.708 (0%) |
| knorm_d3.0 norm:struct unselected | combo | 0.657 (0%) | 0.671 (0%) | 0.667 (0%) | 0.638 (0%) | 0.660 (0%) | 0.665 (0%) | 0.666 (0%) | 0.670 (0%) | 0.671 (0%) |
| knorm_d3.0 norm:all unselected | identity | 0.717 (0%) | 0.752 (0%) | 0.738 (0%) | 0.704 (0%) | 0.722 (0%) | 0.819 (0%) | 0.745 (0%) | 0.818 (0%) | 0.756 (0%) |
| knorm_d3.0 norm:all unselected | combo | 0.625 (0%) | 0.654 (0%) | 0.643 (0%) | 0.623 (0%) | 0.630 (0%) | 0.670 (0%) | 0.643 (0%) | 0.671 (0%) | 0.659 (0%) |
