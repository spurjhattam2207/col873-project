"""Human false positive rate and AUROC of the CodeTracer-style head against training steps (budget test), from K5.
usage: python scripts/rl_budget_fig.py   (writes results/fig_rl_budget.png)
"""
import json
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "scripts")
from attack_report import auroc

d = json.load(open("results/raw/k5/k5_0.json"))
steps = sorted(int(k.split("_")[1]) for k in d)
fpr = [float((np.array(d[f"ct_{s}"]["z_human"]) > 4).mean()) for s in steps]
au = [auroc(np.array([x for r in d[f"ct_{s}"]["z_wm"] for x in r]), np.array(d[f"ct_{s}"]["z_human"])) for s in steps]
fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
ax[0].plot(steps, fpr, marker="o"); ax[0].set_ylabel("human false positive rate (z > 4)"); ax[0].set_ylim(0, 1)
ax[1].plot(steps, au, marker="o"); ax[1].axhline(0.5, color="grey", lw=0.6, ls="--"); ax[1].set_ylabel("AUROC vs human"); ax[1].set_ylim(0.4, 0.7)
for a in ax:
    a.set_xlabel("GRPO step (CodeTracer-style head)")
fig.tight_layout()
fig.savefig("results/fig_rl_budget.png", dpi=160)
print(steps, [round(x, 3) for x in fpr], [round(x, 3) for x in au])
