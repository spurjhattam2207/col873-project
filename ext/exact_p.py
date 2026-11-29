"""Exact binomial test (Fernandez et al. 2023, Three Bricks) in place of the z approximation on the distinct scored pairs.
p = P(Bin(n, gamma) >= green). Compares, per cell and floor: human FPR at z > 4 against human FPR at the same nominal level
(p <= Phi(-4) = 3.17e-5), the share of watermarked samples whose call changes, AUROC by z and by -log p, and the nominal-vs-actual FPR
of the z-test at small n (human code, floor 5 and 20) at p <= 0.01 and 0.05.
usage: python -m ext.exact_p > results_ext/exact_p.md
"""
import numpy as np
from scipy.stats import binom, norm

from ext import common as C, core

pairs, index = core.load()
P4 = norm.sf(4)


def stats(sset, a, det, floor):
    out = []
    for row in index[sset][a]:
        for h in row:
            if not h:
                out.append((0.0, 0.5, 0))
                continue
            _, g, _ = pairs[h][det]
            k, m = int(g.sum()), len(g)
            if m < floor:
                out.append((0.0, 0.5, m))  # below the floor: neutral, like z = 0
            else:
                out.append(((k - m / 2) / np.sqrt(m / 4), float(binom.sf(k - 1, m, 0.5)), m))
    return np.array(out)


def main():
    print("# Exact binomial p-values vs the z approximation\n")
    print(f"Nominal z > 4 corresponds to one-sided p <= {P4:.2e}. `calls changed` = share of samples flagged by exactly one of the two rules. "
          "AUROC by -log p equals AUROC by z up to the ranking across different n; texts below the floor get p = 0.5 (z = 0 in the report's convention). `z-test level at small n`: share of human functions with z above the 1% / 5% one-sided normal quantile "
          "against the share with exact p <= 0.01 / 0.05 (the exact test is conservative because the binomial is discrete).\n")
    for floor in (20, 5):
        print(f"\n## Floor {floor}\n")
        print("| detector | set | text | AUROC z | AUROC -log p | flagged z>4 | flagged p<=3.2e-5 | calls changed | human z>2.33 / p<=0.01 | human z>1.645 / p<=0.05 |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for det, cells in (("kgw", ("kgw_d1.0", "kgw_d2.0", "kgw_d3.0")), ("norm:struct", ("knorm_d3.0",)), ("norm:all", ("knorm_d3.0",))):
            for a in ("identity", "combo"):
                hu = stats("human", a, det, floor)
                for c in cells + ("human",):
                    s = hu if c == "human" else stats(c, a, det, floor)
                    az = C.auroc(s[:, 0], hu[:, 0]) if c != "human" else float("nan")
                    ap = C.auroc(-np.log(s[:, 1]), -np.log(hu[:, 1])) if c != "human" else float("nan")
                    fz, fp = s[:, 0] > 4, s[:, 1] <= P4
                    lv = f"{100 * (hu[:, 0] > norm.isf(0.01)).mean():.1f}% / {100 * (hu[:, 1] <= 0.01).mean():.1f}%"
                    lv5 = f"{100 * (hu[:, 0] > norm.isf(0.05)).mean():.1f}% / {100 * (hu[:, 1] <= 0.05).mean():.1f}%"
                    print(f"| {det} | {c} | {a} | {az:.3f} | {ap:.3f} | {100 * fz.mean():.1f}% | {100 * fp.mean():.1f}% | {100 * (fz != fp).mean():.1f}% | "
                          f"{lv if c == 'human' else ''} | {lv5 if c == 'human' else ''} |")


if __name__ == "__main__":
    main()
