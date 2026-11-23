"""Bootstrap CI (over problems) of pass@1 for the unselected pool and for the best-of-k picks.

usage: python scripts/pass_ci.py > results/pass_ci.md
"""
import glob
import json

import numpy as np

rng = np.random.default_rng(0)
B = 1000
print("# pass@1 of best-of-k picks with 95% CI (bootstrap over problems, HumanEval)\n")
print("| cell | selection | pass@1 | 95% CI | paired difference vs unselected |\n| --- | --- | --- | --- | --- |")
for f in sorted(glob.glob("results/raw/picks_*.json")):
    d = json.load(open(f))
    name = d["cell"].replace("k1_", "", 1)
    for g in (0, 1):
        k1 = json.load(open(f"results/raw/k1/k1_{g}.json"))
        if name in k1:
            passed = np.array(k1[name]["passed"], float)
    n = len(passed)
    rows = {"none": passed.mean(1)}
    for m, p in d["picks"].items():
        rows[m] = np.array([passed[i][p[i]] for i in range(n)])
    for m, v in rows.items():
        idxs = [rng.integers(0, n, n) for _ in range(B)]
        lo, hi = np.percentile([v[i].mean() * 100 for i in idxs], [2.5, 97.5])
        if m == "none":
            diff = "-"
        else:
            dl, dh = np.percentile([(v[i] - rows["none"][i]).mean() * 100 for i in idxs], [2.5, 97.5])
            diff = f"{100 * (v - rows['none']).mean():+.1f} [{dl:+.1f}, {dh:+.1f}]"
        print(f"| {name} ({d['detector']}) | {m} | {100 * v.mean():.1f} | [{lo:.1f}, {hi:.1f}] | {diff} |")
