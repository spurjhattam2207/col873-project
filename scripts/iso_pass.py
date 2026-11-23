"""Trade-off between pass@1 and detection: one point per (method, delta), AUROC vs human clean and under the combined attack.

Reads the attack JSONs (scripts/attack_eval.py, attack_rescore.py), pass@1 from the generation JSONs (n=10 per problem).
Also reads off AUROC at pass@1 equal to base minus 2 and minus 5 points by linear interpolation along each method's
points; a method that has no point on both sides of the target gets "n/a" (we do not extrapolate).
usage: python scripts/iso_pass.py > results/iso_pass.md   (writes results/fig_tradeoff.png)
"""
import json
import sys

import numpy as np

sys.path.insert(0, "scripts")
from attack_report import auroc, load, pick

R = "results/raw/"
BASE = 67.0  # K1 base pass@1, HumanEval n=10


def pass1(group, cell):
    out = {}
    import glob
    for f in glob.glob(f"{R}{group}/{group}_*.json"):
        out.update(json.load(open(f)))
    return out[cell]["summary"]["pass1"]


# family -> list of (delta label, generation group, cell, attack source, tag at floor 20, tag at floor 5)
FAM = {
    "KGW": [(d, "k1", f"kgw_d{d}", f"k1_kgw_d{d}", "", "kgw5_") for d in ("1.0", "2.0", "3.0")],
    "KGW-norm struct": [(d, "k1", f"knorm_d{d}", f"k1_knorm_d{d}", "normS_", "normS5_") for d in ("2.0", "3.0", "4.0")],
    "KGW-norm all": [(d, "k1", f"knorm_d{d}", f"k1_knorm_d{d}", "normA_", "normA5_") for d in ("2.0", "3.0", "4.0")],
    "B (switch off) m64": [(d, "k1b", f"b_m64_d{d}_t-1", f"k1b_b_m64_d{d}_t-1", "bk64_", "bk645_") for d in ("2.0", "3.0")],
    "B-norm m64": [(d, "k1b", f"bnorm_m64_d{d}_t-1", f"k1b_bnorm_m64_d{d}_t-1", "bn64_", "bn645_") for d in ("2.0", "3.0")],
    "B-norm m1024": [(d, "k1b", f"bnorm_m1024_d{d}_t-1", f"k1b_bnorm_m1024_d{d}_t-1", "bn1024_", "bn10245_") for d in ("2.0", "3.0")],
}
EXTRA = sys.argv[1:]  # optional family=json file with more rows, same format (used for the K8 cells)


def point(src, tag):
    pre = f"{R}attack_he_{tag}"
    pos, hum = load(pre, src), load(pre, "human")
    n = pos["n"]
    return [auroc(pick(pos["z"][a], range(n)), pick(hum["z"][a], range(n))) for a in ("identity", "combo")]


def interp(xs, ys, target):
    o = np.argsort(xs)
    xs, ys = np.array(xs)[o], np.array(ys)[o]
    return float(np.interp(target, xs, ys)) if xs[0] <= target <= xs[-1] else float("nan")


pts = {}
for fam, rows in FAM.items():
    for floor, idx in ((20, 4), (5, 5)):
        for d, grp, cell, src, t20, t5 in rows:
            try:
                clean, combo = point(src, (t20, t5)[idx - 4])
            except FileNotFoundError:
                continue
            pts.setdefault((fam, floor), []).append((float(d), pass1(grp, cell), clean, combo))

print("# Pass@1 against detection (HumanEval, OpenCoder-1.5B-Instruct)\n")
print(f"Base pass@1 {BASE}. AUROC vs human code; clean and under the combined attack (strip, rename, black). "
      "Floor = minimum scored pairs for a non-zero z, applied to every method alike. Interpolated rows read AUROC at "
      "pass@1 = base minus 2 (65.0) and minus 5 (62.0); n/a means the method has no tested delta on both sides.\n")
for floor in (20, 5):
    print(f"## Floor {floor}\n")
    print("| method | delta | pass@1 | AUROC clean | AUROC combo |\n| --- | --- | --- | --- | --- |")
    for fam in FAM:
        for d, p, c, cb in sorted(pts.get((fam, floor), [])):
            print(f"| {fam} | {d} | {p:.1f} | {c:.3f} | {cb:.3f} |")
    print("\n| method | clean at -2 | clean at -5 | combo at -2 | combo at -5 |\n| --- | --- | --- | --- | --- |")
    for fam in FAM:
        v = pts.get((fam, floor), [])
        if len(v) < 2:
            continue
        xs = [x[1] for x in v]
        cell = lambda col, t: interp(xs, [x[col] for x in v], t)
        f = lambda x: "n/a" if x != x else f"{x:.3f}"
        print(f"| {fam} | {f(cell(2, BASE - 2))} | {f(cell(2, BASE - 5))} | {f(cell(3, BASE - 2))} | {f(cell(3, BASE - 5))} |")
    print()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, col, title in ((axes[0], 2, "clean"), (axes[1], 3, "combined attack")):
    for fam in FAM:
        v = sorted(pts.get((fam, 5), []), key=lambda x: x[1])
        if v:
            ax.plot([x[1] for x in v], [x[col] for x in v], marker="o", label=fam)
    ax.axhline(0.5, color="grey", lw=0.6, ls="--")
    ax.axvline(BASE, color="grey", lw=0.6, ls=":")
    ax.set_xlabel("pass@1 (HumanEval, n=10)")
    ax.set_title(title)
axes[0].set_ylabel("AUROC vs human (floor 5)")
axes[0].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig("results/fig_tradeoff.png", dpi=160)
