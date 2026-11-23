# K8: low deltas, structural-only bias, key variance, h=2 and gamma=0.25 (HumanEval, OpenCoder-1.5B-Instruct)

AUROC vs human on clean and combined-attack text; floor = minimum distinct scored pairs; first 4 samples per problem (first 2 for key cells). pass@1 is over all samples of the cell.

| cell | detector | pass@1 | clean f20 | combo f20 | clean f5 | combo f5 |
| --- | --- | --- | --- | --- | --- | --- |
| knorm_d1.0 | struct | 66.2 | 0.521 | 0.513 | 0.552 | 0.542 |
| knorm_d1.0 | all | 66.2 | 0.554 | 0.530 | 0.538 | 0.505 |
| knorm_d1.5 | struct | 65.5 | 0.538 | 0.530 | 0.578 | 0.564 |
| knorm_d1.5 | all | 65.5 | 0.590 | 0.543 | 0.580 | 0.519 |
| knorm_struct_d2.0 | struct | 62.8 | 0.563 | 0.545 | 0.599 | 0.577 |
| knorm_struct_d2.0 | all | 62.8 | 0.572 | 0.535 | 0.557 | 0.518 |
| knorm_struct_d3.0 | struct | 59.9 | 0.598 | 0.576 | 0.653 | 0.624 |
| knorm_struct_d3.0 | all | 59.9 | 0.604 | 0.580 | 0.595 | 0.562 |
| knorm_struct_d4.0 | struct | 46.3 | 0.617 | 0.592 | 0.702 | 0.663 |
| knorm_struct_d4.0 | all | 46.3 | 0.642 | 0.601 | 0.633 | 0.580 |
| knorm_struct_d6.0 | struct | 21.6 | 0.590 | 0.584 | 0.717 | 0.696 |
| knorm_struct_d6.0 | all | 21.6 | 0.601 | 0.568 | 0.605 | 0.561 |
| knorm_h2_d3.0 | struct h=2 | 54.5 | 0.550 | 0.547 | 0.619 | 0.593 |
| knorm_h2_d3.0 | all h=2 | 54.5 | 0.656 | 0.605 | 0.667 | 0.603 |
| knorm_g25_d3.0 | struct g=.25 | 54.0 | 0.593 | 0.587 | 0.668 | 0.654 |
| knorm_g25_d3.0 | all g=.25 | 54.0 | 0.668 | 0.612 | 0.681 | 0.613 |
| b_m64_d1.0_t-1 | keyed m64 | 62.8 | 0.605 | 0.590 | 0.614 | 0.567 |
| bnorm_m64_d1.0_t-1 | bnorm m64 struct | 64.8 | 0.538 | 0.514 | 0.550 | 0.539 |
| knorm_d3.0_key101 | struct | 57.0 | 0.599 | 0.582 | 0.664 | 0.631 |
| knorm_d3.0_key101 | all | 57.0 | 0.737 | 0.652 | 0.741 | 0.639 |
| kgw_d3.0_key101 | kgw | 42.4 | 0.657 | 0.625 | 0.658 | 0.625 |
| knorm_d3.0_key102 | struct | 57.0 | 0.523 | 0.519 | 0.639 | 0.599 |
| knorm_d3.0_key102 | all | 57.0 | 0.653 | 0.572 | 0.696 | 0.593 |
| kgw_d3.0_key102 | kgw | 54.6 | 0.762 | 0.622 | 0.773 | 0.656 |
| knorm_d3.0_key103 | struct | 57.6 | 0.566 | 0.562 | 0.654 | 0.628 |
| knorm_d3.0_key103 | all | 57.6 | 0.658 | 0.609 | 0.693 | 0.626 |
| kgw_d3.0_key103 | kgw | 58.5 | 0.791 | 0.660 | 0.784 | 0.643 |
| knorm_d3.0_key104 | struct | 57.6 | 0.589 | 0.599 | 0.658 | 0.627 |
| knorm_d3.0_key104 | all | 57.6 | 0.685 | 0.631 | 0.706 | 0.635 |
| kgw_d3.0_key104 | kgw | 54.6 | 0.730 | 0.639 | 0.743 | 0.654 |
| knorm_d3.0_key105 | struct | 56.7 | 0.558 | 0.538 | 0.627 | 0.595 |
| knorm_d3.0_key105 | all | 56.7 | 0.683 | 0.639 | 0.701 | 0.659 |
| kgw_d3.0_key105 | kgw | 52.4 | 0.751 | 0.634 | 0.779 | 0.653 |

## Key variance (5 keys, n=2 samples per problem)

| method | pass@1 mean (sd) | clean f5 mean (sd) | combo f5 mean (sd) |
| --- | --- | --- | --- |
| knorm_d3.0 struct | 57.2 (0.4) | 0.648 (0.014) | 0.616 (0.016) |
| knorm_d3.0 all | 57.2 (0.4) | 0.707 (0.018) | 0.630 (0.022) |
| kgw_d3.0 kgw | 52.5 (5.4) | 0.747 (0.047) | 0.646 (0.012) |
