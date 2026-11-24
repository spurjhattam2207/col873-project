# RL training logs (MBPP-train, 4 prompts x 8 rollouts per step)

25-step means. `z excess` is the watermark z of the rollouts minus the z of unbiased rollouts from the same prompts (attacked z for A and C, the head's own z for the budget test); `pass` is the rollout pass rate.

| run | steps | window | reward | pass | z excess | z attacked |
| --- | --- | --- | --- | --- | --- | --- |
| budget test (CodeTracer-style, 500 steps) | 500 | first 25 | 0.573 | 0.466 | 0.168 | 2.188 |
| budget test (CodeTracer-style, 500 steps) | 500 | middle 25 | 0.700 | 0.507 | 0.303 | 3.928 |
| budget test (CodeTracer-style, 500 steps) | 500 | last 25 | 0.728 | 0.535 | 0.152 | 5.813 |
| idea A, seed 1 | 250 | first 25 | 0.514 | 0.450 | 0.237 | 0.491 |
| idea A, seed 1 | 250 | middle 25 | 0.543 | 0.460 | 0.306 | 0.547 |
| idea A, seed 1 | 250 | last 25 | 0.569 | 0.464 | 0.402 | 0.625 |
| idea A, seed 2 | 250 | first 25 | 0.570 | 0.479 | 0.327 | 0.521 |
| idea A, seed 2 | 250 | middle 25 | 0.533 | 0.435 | 0.360 | 0.583 |
| idea A, seed 2 | 250 | last 25 | 0.558 | 0.456 | 0.376 | 0.547 |
| idea A, seed 3 | 250 | first 25 | 0.515 | 0.453 | 0.238 | 0.389 |
| idea A, seed 3 | 250 | middle 25 | 0.520 | 0.432 | 0.325 | 0.546 |
| idea A, seed 3 | 250 | last 25 | 0.570 | 0.471 | 0.370 | 0.509 |
| idea A, seed 4 | 250 | first 25 | 0.530 | 0.459 | 0.242 | 0.445 |
| idea A, seed 4 | 250 | middle 25 | 0.484 | 0.385 | 0.360 | 0.592 |
| idea A, seed 4 | 250 | last 25 | 0.544 | 0.435 | 0.411 | 0.534 |
| idea C (static reward) | 250 | first 25 | 0.853 | 0.446 | 0.257 | 0.463 |
| idea C (static reward) | 250 | middle 25 | 0.829 | 0.430 | 0.334 | 0.557 |
| idea C (static reward) | 250 | last 25 | 0.903 | 0.475 | 0.349 | 0.594 |
