# Model-free entropy gate at detection (HumanEval, attacked text)

The gate drops pairs whose next-class entropy given the context, counted over MBPP-train solutions, is below tau (contexts seen under 3 times stay in). Same K1 generations, only the detector changes. Columns are AUROC vs human on problems 0-81 (dev, where tau is chosen) and 82-163 (test, reported). tau = 0 is the ungated detector.

## Floor 20

| method | tau | clean dev | clean test | combo dev | combo test |
| --- | --- | --- | --- | --- | --- |
| KGW d3 | 0.0 | 0.711 | 0.770 | 0.589 | 0.658 |
| KGW d3 | 0.5 | 0.705 | 0.774 | 0.588 | 0.665 |
| KGW d3 | 1.0 | 0.703 | 0.754 | 0.586 | 0.670 |
| KGW d3 | 1.5 | 0.719 | 0.764 | 0.555 | 0.667 |
| KGW d2 | 0.0 | 0.644 | 0.710 | 0.587 | 0.623 |
| KGW d2 | 0.5 | 0.637 | 0.713 | 0.585 | 0.630 |
| KGW d2 | 1.0 | 0.643 | 0.697 | 0.584 | 0.632 |
| KGW d2 | 1.5 | 0.649 | 0.711 | 0.559 | 0.635 |
| KGW-norm d3 | 0.0 | 0.674 | 0.746 | 0.615 | 0.665 |
| KGW-norm d3 | 0.5 | 0.674 | 0.750 | 0.615 | 0.666 |
| KGW-norm d3 | 1.0 | 0.669 | 0.747 | 0.614 | 0.664 |
| KGW-norm d3 | 1.5 | 0.674 | 0.751 | 0.615 | 0.664 |
| KGW-norm d4 | 0.0 | 0.702 | 0.764 | 0.643 | 0.666 |
| KGW-norm d4 | 0.5 | 0.702 | 0.767 | 0.643 | 0.667 |
| KGW-norm d4 | 1.0 | 0.697 | 0.765 | 0.642 | 0.666 |
| KGW-norm d4 | 1.5 | 0.704 | 0.767 | 0.644 | 0.663 |

## Floor 5

| method | tau | clean dev | clean test | combo dev | combo test |
| --- | --- | --- | --- | --- | --- |
| KGW d3 | 0.0 | 0.731 | 0.759 | 0.572 | 0.649 |
| KGW d3 | 0.5 | 0.729 | 0.766 | 0.571 | 0.657 |
| KGW d3 | 1.0 | 0.732 | 0.749 | 0.574 | 0.660 |
| KGW d3 | 1.5 | 0.728 | 0.761 | 0.560 | 0.637 |
| KGW d2 | 0.0 | 0.661 | 0.703 | 0.576 | 0.626 |
| KGW d2 | 0.5 | 0.657 | 0.709 | 0.573 | 0.633 |
| KGW d2 | 1.0 | 0.663 | 0.694 | 0.575 | 0.632 |
| KGW d2 | 1.5 | 0.658 | 0.702 | 0.557 | 0.614 |
| KGW-norm d3 | 0.0 | 0.699 | 0.743 | 0.596 | 0.663 |
| KGW-norm d3 | 0.5 | 0.699 | 0.745 | 0.596 | 0.664 |
| KGW-norm d3 | 1.0 | 0.696 | 0.742 | 0.595 | 0.662 |
| KGW-norm d3 | 1.5 | 0.696 | 0.745 | 0.594 | 0.664 |
| KGW-norm d4 | 0.0 | 0.746 | 0.781 | 0.646 | 0.675 |
| KGW-norm d4 | 0.5 | 0.746 | 0.782 | 0.646 | 0.676 |
| KGW-norm d4 | 1.0 | 0.743 | 0.780 | 0.646 | 0.675 |
| KGW-norm d4 | 1.5 | 0.744 | 0.780 | 0.647 | 0.674 |

