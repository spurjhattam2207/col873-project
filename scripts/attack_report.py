"""Turn attack_eval JSONs into results/robustness_existing.md and a retention figure.

AUROC and retention use bootstrap resamples over problems (not samples). Samples
with under 20 scored tokens or that fail to parse carry z = 0 (see attack_eval.py).

Each method is given as label:prefix:source. The negatives (<prefix>human, <prefix>base) are scored by that
method's own detector, so the prefix names the detector.

usage: python scripts/attack_report.py --methods kgw2:results/raw/attack_he_:kgw_2.0 rl1:results/raw/attack_he_rl1det_:rl1
"""
import argparse
import json
import sys

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, "scripts")
from attack_eval import ATTACKS

B = 1000
rng = np.random.default_rng(0)


def load(prefix, src):
    d = json.load(open(f"{prefix}{src}.json"))
    z = {a: [[x["z"] for x in row] for row in d["attacks"][a]] for a in ATTACKS}
    parsed = {a: [[x["parsed"] for x in row] for row in d["attacks"][a]] for a in ATTACKS}
    passed = {a: [[x["passed"] for x in row] for row in d["attacks"][a]] for a in ATTACKS}
    return dict(z=z, parsed=parsed, passed=passed, n=len(d["ids"]))


def auroc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def tpr_at_fpr(pos, neg, thr=None):
    t = np.quantile(neg, 0.99) if thr is None else thr
    return float(np.mean(np.asarray(pos) > t))


def pick(rows, idx):
    return np.concatenate([np.asarray(rows[i], float) for i in idx])


def ci(vals):
    v = np.asarray(vals)
    v = v[~np.isnan(v)]
    return np.percentile(v, [2.5, 97.5]) if len(v) else (float("nan"),) * 2


def fmt(x, lo=None, hi=None, p=3):
    if x != x:
        return "n/a"
    s = f"{x:.{p}f}"
    return s + (f" [{lo:.{p}f}, {hi:.{p}f}]" if lo is not None else "")


def cell(pos, neg_by_attack, neg_clean_human, pos_clean_aucs, n, attack, boots):
    """All numbers for one (method, attack) against one negative set."""
    z, nz = pos["z"][attack], neg_by_attack[attack]
    point = auroc(pick(z, range(n)), pick(nz, range(n)))
    clean = auroc(pick(pos["z"]["identity"], range(n)), pick(neg_by_attack["identity"], range(n)))
    bs, rs = [], []
    for idx in boots:
        a = auroc(pick(z, idx), pick(nz, idx))
        c = auroc(pick(pos["z"]["identity"], idx), pick(neg_by_attack["identity"], idx))
        bs.append(a)
        rs.append((a - 0.5) / (c - 0.5) if c - 0.5 > 0.02 else np.nan)
    ret = (point - 0.5) / (clean - 0.5) if clean - 0.5 > 0.02 else float("nan")
    return dict(auroc=point, auroc_ci=ci(bs), ret=ret, ret_ci=ci(rs),
                tpr=tpr_at_fpr(pick(z, range(n)), pick(nz, range(n))),
                tpr_fixed=tpr_at_fpr(pick(z, range(n)), None, np.quantile(pick(neg_clean_human, range(n)), 0.99)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="humaneval")
    ap.add_argument("--methods", nargs="+", required=True, help="label:prefix:source")
    ap.add_argument("--out", default="results/robustness_existing.md")
    ap.add_argument("--fig", default="results/fig_retention.png")
    a = ap.parse_args()

    specs = [m.split(":") for m in a.methods]
    ms = {lab: dict(pos=load(pre, src), human=load(pre, "human"), base=load(pre, "base")) for lab, pre, src in specs}
    n = next(iter(ms.values()))["human"]["n"]
    boots = [rng.integers(0, n, n) for _ in range(B)]

    lines = [f"# Robustness of cached methods: {a.task}", "",
             "Scoring: completion-only (entry function body, signature and docstring dropped), first h=1 position skipped, "
             "KGW gamma 0.5 with n-gram dedupe. Samples under 20 scored tokens or that fail to parse have z = 0. "
             f"AUROC and retention: bootstrap 95% CI over problems ({B} resamples, seed 0). "
             "Retention = (attacked AUROC - 0.5) / (clean AUROC - 0.5), blank when clean AUROC is under 0.52. "
             "TPR(adaptive) uses the 99th percentile of the attacked negatives; TPR(fixed) uses the 99th percentile of "
             "unattacked human code. With 164 human negatives the 1% FPR threshold sits on 1 to 2 samples, so TPR is coarse.",
             ""]
    res = {}
    for neg_name in ("human", "base"):
        lines += [f"## Negatives: {neg_name} code", "",
                  "| method | attack | parsed | pass | mean z | AUROC | retention | TPR(adaptive) | TPR(fixed) |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for lab, m in ms.items():
            pos, neg = m["pos"], m[neg_name]
            for atk in ATTACKS:
                flat = lambda d: np.concatenate([np.asarray(r, float) for r in d[atk]])
                c = cell(pos, neg["z"], m["human"]["z"]["identity"], None, n, atk, boots)
                res[(neg_name, lab, atk)] = c
                lines.append(f"| {lab} | {atk} | {flat(pos['parsed']).mean():.3f} | {flat(pos['passed']).mean():.3f} | "
                             f"{flat(pos['z']).mean():+.2f} | {fmt(c['auroc'], *c['auroc_ci'])} | "
                             f"{fmt(c['ret'], *c['ret_ci'], p=2)} | {c['tpr']:.3f} | {c['tpr_fixed']:.3f} |")
        lines.append("")
    open(a.out, "w").write("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labs = list(ms)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.8 / len(labs)
    for k, lab in enumerate(labs):
        vals = [res[("human", lab, atk)]["ret"] for atk in ATTACKS[1:]]
        errs = np.array([[res[("human", lab, atk)]["ret"] - res[("human", lab, atk)]["ret_ci"][0],
                          res[("human", lab, atk)]["ret_ci"][1] - res[("human", lab, atk)]["ret"]] for atk in ATTACKS[1:]]).T
        ax.bar(np.arange(len(vals)) + k * w, vals, w, yerr=np.nan_to_num(errs), label=lab, capsize=2)
    ax.set_xticks(np.arange(len(ATTACKS) - 1) + 0.4 - w / 2, ATTACKS[1:])
    ax.axhline(1, color="grey", lw=0.6, ls="--")
    ax.set_ylabel("retention of AUROC vs human")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(a.fig, dpi=160)
    print("wrote", a.out, a.fig)


if __name__ == "__main__":
    main()
