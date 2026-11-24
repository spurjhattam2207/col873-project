"""Training curves and summary table for the RL runs (budget test ct, ideas A and C), from the GRPO logs.

Reads results/raw/k3/grpo_{ct,A}.jsonl, results/raw/k3c/grpo_{C,A_s2}.jsonl and results/raw/k3d/grpo_{A_s3,A_s4}.jsonl; writes results/fig_rl_curves.png and prints
a table of 25-step means at the start, the middle and the end of each run.
usage: python scripts/rl_curves.py > results/rl_training.md
"""
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = {"budget test (CodeTracer-style, 500 steps)": "results/raw/k3/grpo_ct.jsonl",
        "idea A, seed 1": "results/raw/k3/grpo_A.jsonl",
        "idea A, seed 2": "results/raw/k3c/grpo_A_s2.jsonl",
        "idea A, seed 3": "results/raw/k3d/grpo_A_s3.jsonl",
        "idea A, seed 4": "results/raw/k3d/grpo_A_s4.jsonl",
        "idea C (static reward)": "results/raw/k3c/grpo_C.jsonl"}
runs = {n: [json.loads(l) for l in open(f)] for n, f in RUNS.items() if os.path.exists(f)}
print("# RL training logs (MBPP-train, 4 prompts x 8 rollouts per step)\n")
print("25-step means. `z excess` is the watermark z of the rollouts minus the z of unbiased rollouts from the same prompts "
      "(attacked z for A and C, the head's own z for the budget test); `pass` is the rollout pass rate.\n")
print("| run | steps | window | reward | pass | z excess | z attacked |\n| --- | --- | --- | --- | --- | --- | --- |")
for n, r in runs.items():
    for lo, hi, w in ((0, 25, "first 25"), (len(r) // 2 - 12, len(r) // 2 + 13, "middle 25"), (len(r) - 25, len(r), "last 25")):
        s = r[lo:hi]
        m = lambda k: np.mean([x[k] for x in s])
        print(f"| {n} | {len(r)} | {w} | {m('reward'):.3f} | {m('pass_'):.3f} | {m('z_excess'):.3f} | {m('z_att'):.3f} |")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for n, r in runs.items():
    for a, key in zip(ax, ("z_excess", "pass_")):
        v = np.convolve([x[key] for x in r], np.ones(25) / 25, mode="valid")
        a.plot(np.arange(len(v)) + 25, v, label=n)
ax[0].set_ylabel("z excess over unbiased (25-step mean)")
ax[1].set_ylabel("rollout pass rate (25-step mean)")
for a in ax:
    a.set_xlabel("GRPO step")
ax[0].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig("results/fig_rl_curves.png", dpi=160)
