# Learned feature detector (train: prompt A, problems 0-81; test: prompt B, problems 82-163)

train 163 bodies, test 162 bodies.

| detector | AUROC [95% CI over test problems] |
| --- | --- |
| norm all z (h=1) | 0.569 [0.517, 0.626] |
| norm struct z | 0.553 [0.501, 0.605] |
| norm all z (h=0) | 0.539 [0.494, 0.579] |
| learned combination | 0.548 [0.496, 0.604] |
