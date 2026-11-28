"""M4: quality-aware selection on the four idea-A heads vs quality+robust KGW d1 and d2 (same pipeline, floor 20 and 5).
Needs results_ext/raw/m4_logprobs.jsonl (Kaggle) . usage: python -m ext.m4_eval > results_ext/m4_heads.md
"""
import gzip
import json
import pickle

import numpy as np

from ext import common as C, core

n = 164
SEEDS = ["A_200", "A_s2_200", "A_s3_200", "A_s4_200"]
hp = pickle.load(gzip.open("results_ext/raw/m4_pairs.pkl.gz", "rb"))
hi = json.load(gzip.open("results_ext/raw/m4_index.json.gz", "rt"))
pairs, index = core.load()
idxs = core.boot_idx()
LP = {}
for l in open("results_ext/raw/m4_logprobs.jsonl"):
    r = json.loads(l)
    LP.setdefault(r["key"], np.full((n, 10), np.nan))[int(r["id"].split("/")[1]), r["j"]] = r["lp"]
SRCF = {"A_200": "results/raw/k10/k10_0.json", "A_s2_200": "results/raw/k10/k10_0.json",
        "A_s3_200": "results/raw/k10b/rlgen_A_s3_200.json", "A_s4_200": "results/raw/k10b/rlgen_A_s4_200.json"}


def Zhead(cell, a, det, floor):
    return np.array([[core.z_plain(hp[h], det, floor) if h else 0.0 for h in row] for row in hi[cell][a]])


def pick(Sid, Scb, L, mode):
    rob = np.minimum(Sid, Scb)
    if mode == "unselected":
        return None
    if mode == "robust":
        return rob.argmax(1)
    keep = np.argsort(-L, 1)[:, :5]
    return np.array([keep[i][rob[i, keep[i]].argmax()] for i in range(n)])


def evaluate(S, Hn, passed, p):
    sel = lambda M: [M[i] for i in range(n)] if p is None else [M[i, p[i]] for i in range(n)]
    p1 = 100 * (passed.mean() if p is None else np.mean([passed[i, p[i]] for i in range(n)]))
    return p1, {a: sel(S[a]) for a in ("identity", "combo")}


def vec_auroc(pos, neg, ix):
    return C.auroc(np.concatenate([np.atleast_1d(pos[i]) for i in ix]), neg[ix])


out = ["# M4: quality-aware selection on the idea-A heads (4 seeds, 200 steps), HumanEval, OpenCoder-1.5B-Instruct\n",
       "10 samples per problem per seed. `quality+robust` keeps the top half by the unbiased model's mean token log-probability, then takes the argmax of min(clean z, combo z) "
       "(strip, rename, black). Heads are scored with the head-free norm detector (`struct` and `all`); KGW d1 and d2 with their own detector, default key. AUROC vs human solutions "
       "(attacked alike for combo); 95% CI by bootstrap over problems (1000 resamples, seed 0).\n"]
summary = []
for floor in (20, 5):
    out.append(f"\n## Floor {floor}\n")
    out.append("| method | detector | selection | pass@1 | clean AUROC | combo AUROC | FPR z>4 clean |\n| --- | --- | --- | --- | --- | --- | --- |")
    store = {}
    for det in ("norm:struct", "norm:all"):
        Hn = {a: core.matrix("human", a, det, floor)[:, 0] for a in ("identity", "combo")}
        for cell in SEEDS:
            passed = np.array(json.load(open(SRCF[cell]))[cell]["passed"], float)
            S = {a: Zhead(cell, a, det, floor) for a in ("identity", "combo")}
            for mode in ("unselected", "robust", "quality+robust"):
                p1, pos = evaluate(S, Hn, passed, pick(S["identity"], S["combo"], LP[cell], mode))
                store[(cell, det, mode)] = (pos, Hn)
                r = [core.auroc_ci(pos[a], Hn[a], idxs) for a in ("identity", "combo")]
                out.append(f"| head {cell} | {det} | {mode} | {p1:.1f} | " + " | ".join(f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]" for x in r) + f" | {100 * core.human_fpr(Hn['identity']):.1f}% |")
    Hk = {a: core.matrix("human", a, "kgw", floor)[:, 0] for a in ("identity", "combo")}
    for cell in ("kgw_d1.0", "kgw_d2.0"):
        passed = np.array(C.k1_cell(cell)["passed"], float)
        L = np.array(json.load(open(f"results/raw/logprobs_{cell}.json")))
        S = {a: core.matrix(cell, a, "kgw", floor) for a in ("identity", "combo")}
        for mode in ("unselected", "robust", "quality+robust"):
            p1, pos = evaluate(S, Hk, passed, pick(S["identity"], S["combo"], L, mode))
            store[(cell, "kgw", mode)] = (pos, Hk)
            r = [core.auroc_ci(pos[a], Hk[a], idxs) for a in ("identity", "combo")]
            out.append(f"| {cell} | kgw | {mode} | {p1:.1f} | " + " | ".join(f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]" for x in r) + f" | {100 * core.human_fpr(Hk['identity']):.1f}% |")
    out.append(f"\n### Four-seed mean and sd, quality+robust, floor {floor}, and paired differences head minus KGW (per seed, 95% CI)\n")
    out.append("| detector | KGW baseline | metric | head mean (sd over 4 seeds) | KGW | mean diff (sd over seeds) | per-seed diffs [95% CI] | clears seed spread |\n| --- | --- | --- | --- | --- | --- | --- | --- |")
    for det in ("norm:struct", "norm:all"):
        for kc in ("kgw_d1.0", "kgw_d2.0"):
            for a, nm in (("identity", "clean"), ("combo", "combo")):
                pts, diffs, cis = [], [], []
                kpos, kneg = store[(kc, "kgw", "quality+robust")]
                kp = C.auroc(np.concatenate([np.atleast_1d(x) for x in kpos[a]]), kneg[a])
                for cell in SEEDS:
                    pos, Hn = store[(cell, det, "quality+robust")]
                    v = C.auroc(np.concatenate([np.atleast_1d(x) for x in pos[a]]), Hn[a])
                    d = [vec_auroc(pos[a], Hn[a], ix) - vec_auroc(kpos[a], kneg[a], ix) for ix in idxs]
                    pts.append(v)
                    diffs.append(v - kp)
                    cis.append(np.percentile(d, [2.5, 97.5]))
                m, s = np.mean(diffs), np.std(diffs, ddof=1)
                clears = "yes" if (m - 2 * s) > 0 else "no"
                out.append(f"| {det} | {kc} | {nm} AUROC | {np.mean(pts):.3f} ({np.std(pts, ddof=1):.3f}) | {kp:.3f} | {m:+.3f} ({s:.3f}) | " +
                           ", ".join(f"{d:+.3f} [{c[0]:+.3f}, {c[1]:+.3f}]" for d, c in zip(diffs, cis)) + f" | {clears} |")
    out.append("\n`clears seed spread` = mean difference more than 2 sd above zero, where sd is over the four seeds.")
print("\n".join(out))
