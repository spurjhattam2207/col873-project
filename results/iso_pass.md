# Pass@1 against detection (HumanEval, OpenCoder-1.5B-Instruct)

Base pass@1 67.0. AUROC vs human code; clean and under the combined attack (strip, rename, black). Floor = minimum scored pairs for a non-zero z, applied to every method alike. Interpolated rows read AUROC at pass@1 = base minus 2 (65.0) and minus 5 (62.0); n/a means the method has no tested delta on both sides.

## Floor 20

| method | delta | pass@1 | AUROC clean | AUROC combo |
| --- | --- | --- | --- | --- |
| KGW | 1.0 | 66.3 | 0.621 | 0.578 |
| KGW | 2.0 | 58.8 | 0.677 | 0.606 |
| KGW | 3.0 | 49.6 | 0.740 | 0.621 |
| KGW-norm struct | 2.0 | 62.0 | 0.557 | 0.547 |
| KGW-norm struct | 3.0 | 57.6 | 0.587 | 0.581 |
| KGW-norm struct | 4.0 | 48.8 | 0.619 | 0.608 |
| KGW-norm all | 2.0 | 62.0 | 0.635 | 0.571 |
| KGW-norm all | 3.0 | 57.6 | 0.710 | 0.638 |
| KGW-norm all | 4.0 | 48.8 | 0.732 | 0.652 |
| B (switch off) m64 | 2.0 | 56.1 | 0.652 | 0.625 |
| B (switch off) m64 | 3.0 | 45.1 | 0.691 | 0.652 |
| B-norm m64 | 2.0 | 61.2 | 0.561 | 0.547 |
| B-norm m64 | 3.0 | 57.8 | 0.608 | 0.573 |
| B-norm m1024 | 2.0 | 60.9 | 0.541 | 0.538 |
| B-norm m1024 | 3.0 | 57.1 | 0.590 | 0.586 |

| method | clean at -2 | clean at -5 | combo at -2 | combo at -5 |
| --- | --- | --- | --- | --- |
| KGW | 0.631 | 0.653 | 0.583 | 0.594 |
| KGW-norm struct | n/a | n/a | n/a | n/a |
| KGW-norm all | n/a | n/a | n/a | n/a |
| B (switch off) m64 | n/a | n/a | n/a | n/a |
| B-norm m64 | n/a | n/a | n/a | n/a |
| B-norm m1024 | n/a | n/a | n/a | n/a |

## Floor 5

| method | delta | pass@1 | AUROC clean | AUROC combo |
| --- | --- | --- | --- | --- |
| KGW | 1.0 | 66.3 | 0.618 | 0.564 |
| KGW | 2.0 | 58.8 | 0.682 | 0.598 |
| KGW | 3.0 | 49.6 | 0.745 | 0.609 |
| KGW-norm struct | 2.0 | 62.0 | 0.620 | 0.601 |
| KGW-norm struct | 3.0 | 57.6 | 0.679 | 0.656 |
| KGW-norm struct | 4.0 | 48.8 | 0.729 | 0.699 |
| KGW-norm all | 2.0 | 62.0 | 0.639 | 0.549 |
| KGW-norm all | 3.0 | 57.6 | 0.719 | 0.630 |
| KGW-norm all | 4.0 | 48.8 | 0.762 | 0.661 |
| B (switch off) m64 | 2.0 | 56.1 | 0.653 | 0.590 |
| B (switch off) m64 | 3.0 | 45.1 | 0.695 | 0.621 |
| B-norm m64 | 2.0 | 61.2 | 0.609 | 0.597 |
| B-norm m64 | 3.0 | 57.8 | 0.695 | 0.668 |
| B-norm m1024 | 2.0 | 60.9 | 0.611 | 0.589 |
| B-norm m1024 | 3.0 | 57.1 | 0.684 | 0.656 |

| method | clean at -2 | clean at -5 | combo at -2 | combo at -5 |
| --- | --- | --- | --- | --- |
| KGW | 0.629 | 0.655 | 0.571 | 0.584 |
| KGW-norm struct | n/a | n/a | n/a | n/a |
| KGW-norm all | n/a | n/a | n/a | n/a |
| B (switch off) m64 | n/a | n/a | n/a | n/a |
| B-norm m64 | n/a | n/a | n/a | n/a |
| B-norm m1024 | n/a | n/a | n/a | n/a |

