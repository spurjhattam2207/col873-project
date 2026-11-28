# M1 variants, floor 20 (AUROC vs human; human FPR at z > 4 in brackets)

| method | condition | plain | EWD, generator, Shannon (primary) | EWD, generator, spike | EWD, proxy codegen-350M, Shannon | EWD, proxy codegen-350M, spike | with prompt (upper bound), Shannon | with prompt (upper bound), spike | released-EWD style: spike, min-shifted, with prompt | spike, min-shifted, no prompt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kgw_d1.0 kgw unselected | identity | 0.627 (0%) | 0.619 (0%) | 0.640 (0%) | 0.581 (0%) | 0.623 (0%) | 0.670 (0%) | 0.650 (0%) | 0.681 (0%) | 0.639 (0%) |
| kgw_d1.0 kgw unselected | combo | 0.586 (0%) | 0.573 (0%) | 0.587 (0%) | 0.540 (0%) | 0.578 (0%) | 0.583 (0%) | 0.594 (0%) | 0.594 (0%) | 0.571 (0%) |
| kgw_d2.0 kgw unselected | identity | 0.691 (0%) | 0.665 (0%) | 0.704 (0%) | 0.639 (0%) | 0.690 (0%) | 0.767 (0%) | 0.724 (0%) | 0.770 (0%) | 0.694 (0%) |
| kgw_d2.0 kgw unselected | combo | 0.613 (0%) | 0.593 (0%) | 0.611 (0%) | 0.572 (0%) | 0.609 (0%) | 0.623 (0%) | 0.624 (0%) | 0.635 (0%) | 0.591 (0%) |
| kgw_d3.0 kgw unselected | identity | 0.742 (0%) | 0.698 (0%) | 0.747 (0%) | 0.680 (0%) | 0.737 (0%) | 0.780 (0%) | 0.760 (0%) | 0.780 (0%) | 0.728 (0%) |
| kgw_d3.0 kgw unselected | combo | 0.638 (0%) | 0.602 (0%) | 0.639 (0%) | 0.596 (0%) | 0.634 (0%) | 0.640 (0%) | 0.649 (0%) | 0.654 (0%) | 0.608 (0%) |
| knorm_d3.0 norm:struct unselected | identity | 0.588 (0%) | 0.554 (0%) | 0.588 (0%) | 0.577 (0%) | 0.585 (0%) | 0.580 (0%) | 0.600 (0%) | 0.590 (0%) | 0.565 (0%) |
| knorm_d3.0 norm:struct unselected | combo | 0.583 (0%) | 0.573 (0%) | 0.581 (0%) | 0.569 (0%) | 0.575 (0%) | 0.571 (0%) | 0.585 (0%) | 0.585 (0%) | 0.574 (0%) |
| knorm_d3.0 norm:all unselected | identity | 0.705 (0%) | 0.720 (0%) | 0.724 (0%) | 0.689 (0%) | 0.713 (0%) | 0.779 (0%) | 0.733 (0%) | 0.783 (0%) | 0.729 (0%) |
| knorm_d3.0 norm:all unselected | combo | 0.631 (0%) | 0.652 (0%) | 0.645 (0%) | 0.622 (0%) | 0.636 (0%) | 0.666 (0%) | 0.646 (0%) | 0.667 (0%) | 0.656 (0%) |
