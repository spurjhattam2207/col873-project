"""C2 report: unselected vs robust pick vs quality+robust pick under held-out mechanical attacks.
usage: python -m ext.c2_eval > results_ext/c2_heldout.md
"""
import gzip
import json
import pickle

import numpy as np

from ext import common as C, core

CELLS = [("kgw_d1.0", "kgw"), ("kgw_d2.0", "kgw"), ("kgw_d3.0", "kgw"), ("knorm_d3.0", "norm:struct")]
HELD = ["yapf", "rename_w", "swap", "unused"]
ALLA = ["identity", "combo"] + HELD
pairs, index = core.load()
cd = json.load(gzip.open("results_ext/raw/c2_index.json.gz", "rt"))
cpairs = pickle.load(gzip.open("results_ext/raw/c2_pairs.pkl.gz", "rb"))
idxs = core.boot_idx()
n = 164


def lp(cell):
    f = f"results/raw/logprobs_{cell}.json"
    try:
        return np.array(json.load(open(f)))
    except FileNotFoundError:
        L = np.full((n, 10), np.nan)
        for l in open(f"results_ext/raw/lp_{cell}.jsonl"):
            r = json.loads(l)
            L[int(r["id"].split("/")[1]), r["j"]] = r["lp"]
        return L


def Z(cell, det, a, floor):
    """[problem][sample] z of a set under attack a (identity/combo from the M1 index, held-out from C2)."""
    if a in ("identity", "combo"):
        return core.matrix(cell, a, det, floor)
    key = f"{cell}|{a}"
    return np.array([[core.z_plain(cpairs[h], det, floor) if h else 0.0 for h in row] for row in cd["index"][key]])


def picks(S, L, k=10):
    rob = np.minimum(S["identity"], S["combo"])
    r1 = rob.argmax(1)
    keep = np.argsort(-L, 1)[:, : k // 2]
    r2 = np.array([keep[i][rob[i, keep[i]].argmax()] for i in range(n)])
    return {"unselected": None, "robust": r1, "quality+robust": r2}


def sel(M, p):
    return [M[i] for i in range(n)] if p is None else [M[i, p[i]] for i in range(n)]


out = ["# C2: held-out mechanical attacks (HumanEval, OpenCoder-1.5B-Instruct, default key)\n",
       "Selection (robust pick: argmax min(clean z, combo z); quality+robust: top half of 10 by unbiased mean token log-prob, then robust pick) "
       "was fitted on clean and combo (strip, rename v1/v2, black) only. The attacks below were never used for selection: "
       "`yapf` (pep8 style), `rename_w` (locals to random English words, separate seed), `swap` (adjacent independent pure assignments, AST-checked), "
       "`unused` (three unused assignments inserted into the entry function). AUROC vs human solutions put through the same attack; "
       "95% CI by bootstrap over problems (1000 resamples, seed 0); retention = (AUROC attacked - 0.5) / (AUROC clean - 0.5). "
       "Human FPR at z > 4 is given for the unattacked human code.\n"]
# applicability and pass rate
out.append("## Applicability and test pass rate of the attacked programs\n")
out.append("| set | attack | not applicable | pass rate clean | pass rate attacked | pass to fail | fail to pass |\n| --- | --- | --- | --- | --- | --- | --- |")
for cell, _ in CELLS + [("human", "")]:
    passed = np.array(C.k1_cell(cell)["passed"], bool) if cell != "human" else np.ones((n, 1), bool)
    for a in HELD:
        m = cd["meta"][f"{cell}|{a}"]
        app = np.array([[x[0] for x in r] for r in m], bool)
        pa = np.array([[x[1] if x[0] else None for x in r] for r in m], object)
        pat = np.where(app, pa, passed).astype(bool)
        out.append(f"| {cell} | {a} | {100 * (1 - app.mean()):.1f}% | {100 * passed.mean():.1f}% | {100 * pat.mean():.1f}% | "
                   f"{int((passed & ~pat).sum())} | {int((~passed & pat).sum())} |")
for floor in (20, 5):
    out.append(f"\n## Floor {floor}\n")
    out.append("| cell | selection | pass@1 | FPR z>4 (clean human) | " + " | ".join(f"AUROC {a}" for a in ALLA) + " | " + " | ".join(f"retention {a}" for a in HELD + ["combo"]) + " |")
    out.append("| --- | --- | --- | --- | " + " | ".join("---" for _ in ALLA) + " | " + " | ".join("---" for _ in HELD + ["combo"]) + " |")
    diffs = []
    for cell, det in CELLS:
        S = {a: Z(cell, det, a, floor) for a in ALLA}
        Hn = {a: (core.matrix("human", a, det, floor)[:, 0] if a in ("identity", "combo") else Z("human", det, a, floor)[:, 0]) for a in ALLA}
        L = lp(cell)
        passed = np.array(C.k1_cell(cell)["passed"], float)
        P = picks(S, L)
        res = {}
        for name, p in P.items():
            pos = {a: sel(S[a], p) for a in ALLA}
            p1 = 100 * (passed.mean() if p is None else np.mean([passed[i, p[i]] for i in range(n)]))
            pt = {a: core.auroc_ci(pos[a], Hn[a], idxs) for a in ALLA}
            # retention CIs from the same resamples
            ret = {}
            for a in HELD + ["combo"]:
                r = []
                for ix in idxs:
                    c = C.auroc(np.concatenate([np.atleast_1d(pos["identity"][i]) for i in ix]), Hn["identity"][ix])
                    x = C.auroc(np.concatenate([np.atleast_1d(pos[a][i]) for i in ix]), Hn[a][ix])
                    r.append((x - .5) / (c - .5) if c > .52 else np.nan)
                lo, hi = np.nanpercentile(r, [2.5, 97.5])
                c0, x0 = pt["identity"][0], pt[a][0]
                ret[a] = f"{(x0 - .5) / (c0 - .5):.2f} [{lo:.2f}, {hi:.2f}]" if c0 > .52 else ""
            res[name] = (pos, pt)
            out.append(f"| {cell} ({det}) | {name} | {p1:.1f} | {100 * core.human_fpr(Hn['identity']):.1f}% | " +
                       " | ".join(f"{pt[a][0]:.3f} [{pt[a][1]:.3f}, {pt[a][2]:.3f}]" for a in ALLA) + " | " + " | ".join(ret[a] for a in HELD + ["combo"]) + " |")
        for name in ("robust", "quality+robust"):
            d = {}
            for a in ALLA:
                v = [C.auroc(np.concatenate([np.atleast_1d(res[name][0][a][i]) for i in ix]), Hn[a][ix]) -
                     C.auroc(np.concatenate([np.atleast_1d(res["unselected"][0][a][i]) for i in ix]), Hn[a][ix]) for ix in idxs]
                lo, hi = np.percentile(v, [2.5, 97.5])
                d[a] = f"{res[name][1][a][0] - res['unselected'][1][a][0]:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            diffs.append(f"| {cell} | {name} minus unselected | " + " | ".join(d[a] for a in ALLA) + " |")
    out.append(f"\nPaired AUROC difference against the unselected pool (same problems, same resamples), floor {floor}:\n")
    out.append("| cell | comparison | " + " | ".join(ALLA) + " |\n| --- | --- | " + " | ".join("---" for _ in ALLA) + " |")
    out += diffs
print("\n".join(out))
