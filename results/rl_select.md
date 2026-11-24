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
| C, 200 steps | struct | 1 | 62.9 | 0.594 | 0.578 |
| C, 200 steps | struct | 3 | 62.7 | 0.648 | 0.637 |
| C, 200 steps | struct | 5 | 61.7 | 0.671 | 0.663 |
| C, 200 steps | struct | 10 | 60.4 | 0.700 | 0.694 |
| C, 200 steps | all | 1 | 63.5 | 0.595 | 0.547 |
| C, 200 steps | all | 3 | 62.2 | 0.651 | 0.606 |
| C, 200 steps | all | 5 | 60.1 | 0.675 | 0.632 |
| C, 200 steps | all | 10 | 57.4 | 0.699 | 0.661 |
| SFT head, switch on | struct | 1 | 61.3 | 0.606 | 0.588 |
| SFT head, switch on | struct | 3 | 60.0 | 0.672 | 0.657 |
| SFT head, switch on | struct | 5 | 60.0 | 0.690 | 0.679 |
| SFT head, switch on | struct | 10 | 60.2 | 0.718 | 0.710 |
| SFT head, switch on | all | 1 | 61.6 | 0.605 | 0.550 |
| SFT head, switch on | all | 3 | 61.3 | 0.669 | 0.624 |
| SFT head, switch on | all | 5 | 60.3 | 0.694 | 0.651 |
| SFT head, switch on | all | 10 | 59.9 | 0.725 | 0.685 |
| KGW d1 | kgw | 1 | 66.3 | 0.623 | 0.574 |
| KGW d1 | kgw | 3 | 64.5 | 0.668 | 0.635 |
| KGW d1 | kgw | 5 | 63.1 | 0.692 | 0.661 |
| KGW d1 | kgw | 10 | 61.6 | 0.716 | 0.688 |
| KGW d2 | kgw | 1 | 59.4 | 0.691 | 0.603 |
| KGW d2 | kgw | 3 | 57.8 | 0.734 | 0.672 |
| KGW d2 | kgw | 5 | 56.7 | 0.756 | 0.700 |
| KGW d2 | kgw | 10 | 56.5 | 0.780 | 0.731 |
