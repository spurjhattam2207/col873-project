"""Paired bootstrap over problems: AUROC(A) - AUROC(B) vs human, per attack, and human FPR at z above 4.

usage: python scripts/paired_boot.py A=prefix:source B=prefix:source ...   (first is the reference method B for all diffs)
Each method's negatives are <prefix>human, scored by that method's own detector.
"""
import sys

import numpy as np

sys.path.insert(0, "scripts")
from attack_eval import ATTACKS
from attack_report import auroc, load, pick

rng = np.random.default_rng(0)
specs = [a.split("=") for a in sys.argv[1:]]
ms = {n: (load(p.split(":")[0], p.split(":")[1]), load(p.split(":")[0], "human")) for n, p in specs}
n = next(iter(ms.values()))[1]["n"]
boots = [rng.integers(0, n, n) for _ in range(1000)]
ref = specs[0][0]
print("human FPR (z>4, clean human):", {k: round(float((np.concatenate([np.asarray(r, float) for r in h['z']['identity']]) > 4).mean()), 3) for k, (_, h) in ms.items()})
for k in ms:
    if k == ref:
        continue
    for atk in ATTACKS:
        d = []
        for idx in boots:
            a = auroc(pick(ms[k][0]["z"][atk], idx), pick(ms[k][1]["z"][atk], idx))
            b = auroc(pick(ms[ref][0]["z"][atk], idx), pick(ms[ref][1]["z"][atk], idx))
            d.append(a - b)
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"{k} - {ref} | {atk:8s} diff {np.mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]")
