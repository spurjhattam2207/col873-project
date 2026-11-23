# Model-free entropy gate at detection, gate context length 3 (HumanEval, attacked text)

The gate drops pairs whose next-class entropy given the last G units (G tokens for KGW), counted over MBPP-train solutions, is below tau (contexts seen under 3 times stay in). Same K1 generations, only the detector changes. Columns are AUROC vs human on problems 0-81 (dev, where tau is chosen) and 82-163 (test, reported). tau = 0 is the ungated detector.

## Floor 20

| method | tau | clean dev | clean test | combo dev | combo test |
| --- | --- | --- | --- | --- | --- |
| KGW d3 | 0.0 | 0.701 | 0.763 | 0.579 | 0.669 |
| KGW d3 | 0.5 | 0.697 | 0.752 | 0.583 | 0.676 |
| KGW d3 | 1.0 | 0.700 | 0.725 | 0.597 | 0.657 |
| KGW d3 | 1.5 | 0.703 | 0.705 | 0.601 | 0.665 |
| KGW d2 | 0.0 | 0.631 | 0.705 | 0.578 | 0.626 |
| KGW d2 | 0.5 | 0.622 | 0.685 | 0.581 | 0.627 |
| KGW d2 | 1.0 | 0.629 | 0.660 | 0.590 | 0.609 |
| KGW d2 | 1.5 | 0.644 | 0.643 | 0.595 | 0.617 |
| KGW-norm d3 | 0.0 | 0.674 | 0.746 | 0.615 | 0.665 |
| KGW-norm d3 | 0.5 | 0.668 | 0.736 | 0.619 | 0.665 |
| KGW-norm d3 | 1.0 | 0.665 | 0.724 | 0.600 | 0.652 |
| KGW-norm d3 | 1.5 | 0.645 | 0.708 | 0.586 | 0.626 |
| KGW-norm d4 | 0.0 | 0.702 | 0.764 | 0.643 | 0.666 |
| KGW-norm d4 | 0.5 | 0.698 | 0.759 | 0.646 | 0.664 |
| KGW-norm d4 | 1.0 | 0.695 | 0.752 | 0.626 | 0.661 |
| KGW-norm d4 | 1.5 | 0.679 | 0.740 | 0.618 | 0.648 |

## Floor 5

| method | tau | clean dev | clean test | combo dev | combo test |
| --- | --- | --- | --- | --- | --- |
| KGW d3 | 0.0 | 0.725 | 0.759 | 0.570 | 0.661 |
| KGW d3 | 0.5 | 0.731 | 0.746 | 0.571 | 0.670 |
| KGW d3 | 1.0 | 0.716 | 0.733 | 0.575 | 0.652 |
| KGW d3 | 1.5 | 0.723 | 0.725 | 0.583 | 0.656 |
| KGW d2 | 0.0 | 0.657 | 0.694 | 0.574 | 0.624 |
| KGW d2 | 0.5 | 0.659 | 0.680 | 0.572 | 0.630 |
| KGW d2 | 1.0 | 0.642 | 0.662 | 0.578 | 0.614 |
| KGW d2 | 1.5 | 0.649 | 0.656 | 0.585 | 0.623 |
| KGW-norm d3 | 0.0 | 0.699 | 0.743 | 0.596 | 0.663 |
| KGW-norm d3 | 0.5 | 0.702 | 0.745 | 0.602 | 0.664 |
| KGW-norm d3 | 1.0 | 0.698 | 0.732 | 0.584 | 0.654 |
| KGW-norm d3 | 1.5 | 0.703 | 0.734 | 0.605 | 0.657 |
| KGW-norm d4 | 0.0 | 0.746 | 0.781 | 0.646 | 0.675 |
| KGW-norm d4 | 0.5 | 0.747 | 0.781 | 0.649 | 0.673 |
| KGW-norm d4 | 1.0 | 0.747 | 0.771 | 0.635 | 0.669 |
| KGW-norm d4 | 1.5 | 0.758 | 0.774 | 0.652 | 0.663 |

