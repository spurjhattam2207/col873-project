# Best-of-k on the RL heads vs KGW at low delta (HumanEval, OpenCoder-1.5B-Instruct, floor 5)

Robust pick among k random samples of the 10 per problem (mean of 30 subsets); AUROC vs human on clean and combined-attack text; k=1 is an unselected sample. RL heads and the SFT head use the head-free norm detector (`struct` scores structural tokens, `all` every class); KGW uses its own detector. KGW is on the default key.

| method | detector | k | pass@1 | clean | combo |
| --- | --- | --- | --- | --- | --- |
| A, 200 steps | struct | 1 | 64.9 | 0.607 | 0.589 |
| A, 200 steps | struct | 3 | 65.8 | 0.667 | 0.654 |
| A, 200 steps | struct | 5 | 65.3 | 0.687 | 0.677 |
| A, 200 steps | struct | 10 | 65.7 | 0.710 | 0.703 |
| A, 200 steps | all | 1 | 64.8 | 0.607 | 0.553 |
| A, 200 steps | all | 3 | 64.6 | 0.671 | 0.626 |
| A, 200 steps | all | 5 | 64.3 | 0.691 | 0.650 |
| A, 200 steps | all | 10 | 63.5 | 0.714 | 0.678 |
| A seed 2, 200 steps | struct | 1 | 64.4 | 0.582 | 0.572 |
| A seed 2, 200 steps | struct | 3 | 64.6 | 0.643 | 0.633 |
| A seed 2, 200 steps | struct | 5 | 63.0 | 0.665 | 0.655 |
| A seed 2, 200 steps | struct | 10 | 61.8 | 0.689 | 0.680 |
| A seed 2, 200 steps | all | 1 | 64.2 | 0.587 | 0.541 |
| A seed 2, 200 steps | all | 3 | 65.0 | 0.647 | 0.607 |
| A seed 2, 200 steps | all | 5 | 63.8 | 0.667 | 0.632 |
| A seed 2, 200 steps | all | 10 | 61.1 | 0.691 | 0.662 |
| A seed 3, 200 steps | struct | 1 | 63.8 | 0.591 | 0.575 |
| A seed 3, 200 steps | struct | 3 | 64.0 | 0.658 | 0.643 |
| A seed 3, 200 steps | struct | 5 | 64.1 | 0.682 | 0.669 |
| A seed 3, 200 steps | struct | 10 | 63.5 | 0.708 | 0.696 |
| A seed 3, 200 steps | all | 1 | 64.1 | 0.595 | 0.545 |
| A seed 3, 200 steps | all | 3 | 64.0 | 0.662 | 0.617 |
| A seed 3, 200 steps | all | 5 | 64.0 | 0.686 | 0.647 |
| A seed 3, 200 steps | all | 10 | 64.5 | 0.712 | 0.680 |
| A seed 4, 200 steps | struct | 1 | 64.3 | 0.597 | 0.588 |
| A seed 4, 200 steps | struct | 3 | 63.9 | 0.666 | 0.660 |
| A seed 4, 200 steps | struct | 5 | 62.6 | 0.692 | 0.689 |
| A seed 4, 200 steps | struct | 10 | 61.3 | 0.720 | 0.719 |
| A seed 4, 200 steps | all | 1 | 63.8 | 0.583 | 0.540 |
| A seed 4, 200 steps | all | 3 | 62.6 | 0.646 | 0.610 |
| A seed 4, 200 steps | all | 5 | 62.4 | 0.668 | 0.637 |
| A seed 4, 200 steps | all | 10 | 61.2 | 0.698 | 0.670 |
| C, 200 steps | struct | 1 | 63.0 | 0.592 | 0.577 |
| C, 200 steps | struct | 3 | 62.7 | 0.648 | 0.638 |
| C, 200 steps | struct | 5 | 61.6 | 0.670 | 0.663 |
| C, 200 steps | struct | 10 | 60.7 | 0.700 | 0.694 |
| C, 200 steps | all | 1 | 63.3 | 0.593 | 0.545 |
| C, 200 steps | all | 3 | 62.2 | 0.653 | 0.611 |
| C, 200 steps | all | 5 | 60.8 | 0.674 | 0.632 |
| C, 200 steps | all | 10 | 57.3 | 0.699 | 0.661 |
| SFT head, switch on | struct | 1 | 61.3 | 0.603 | 0.589 |
| SFT head, switch on | struct | 3 | 59.9 | 0.670 | 0.656 |
| SFT head, switch on | struct | 5 | 60.2 | 0.689 | 0.677 |
| SFT head, switch on | struct | 10 | 60.1 | 0.718 | 0.710 |
| SFT head, switch on | all | 1 | 60.9 | 0.607 | 0.551 |
| SFT head, switch on | all | 3 | 61.0 | 0.667 | 0.621 |
| SFT head, switch on | all | 5 | 61.1 | 0.697 | 0.653 |
| SFT head, switch on | all | 10 | 60.0 | 0.724 | 0.685 |
| KGW d1 | kgw | 1 | 66.1 | 0.626 | 0.574 |
| KGW d1 | kgw | 3 | 64.1 | 0.671 | 0.637 |
| KGW d1 | kgw | 5 | 62.6 | 0.694 | 0.662 |
| KGW d1 | kgw | 10 | 61.6 | 0.716 | 0.688 |
| KGW d2 | kgw | 1 | 58.5 | 0.695 | 0.605 |
| KGW d2 | kgw | 3 | 57.6 | 0.736 | 0.672 |
| KGW d2 | kgw | 5 | 56.9 | 0.755 | 0.700 |
| KGW d2 | kgw | 10 | 56.5 | 0.780 | 0.731 |

## Idea A over seeds (structural scoring)

| k | seeds | pass@1 mean (sd) | clean mean (sd) | combo mean (sd) |
| --- | --- | --- | --- | --- |
| 1 | 4 | 64.4 (0.4) | 0.594 (0.009) | 0.581 (0.008) |
| 3 | 4 | 64.6 (0.7) | 0.658 (0.010) | 0.647 (0.010) |
| 5 | 4 | 63.8 (1.0) | 0.681 (0.010) | 0.673 (0.012) |
| 10 | 4 | 63.1 (1.7) | 0.707 (0.011) | 0.700 (0.014) |
