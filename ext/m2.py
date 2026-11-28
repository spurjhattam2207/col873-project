"""M2: author-level (pooled) detection. For N in NS, 1000 draws of N distinct problems; the watermarked set is one candidate per problem
(random among the available samples for unselected methods, the pick for selected ones), the human set the human solutions of N distinct problems
(drawn independently of the watermarked draw would hide nothing here: both use the same problem indices, as a pooled author test would).
One z-test over the pooled distinct pairs. AUROC over the 1000 watermarked vs 1000 human pooled z; human FPR at z > 4; TPR at 1% FPR.
usage: python -m ext.m2   (writes results_ext/m2_pooled.md, m2_pooled.json, fig_m2_pooled.png)
"""
import gzip
import json
import pickle
import sys
from statistics import NormalDist

import numpy as np

from ext import common as C, core, pool

NS = [1, 2, 5, 10, 20, 50, 100]
B = 1000
n = 164
main_pairs, main_index = core.load()
paraA_pairs = pickle.load(gzip.open("results_ext/raw/paraA_pairs.pkl.gz", "rb"))
paraA_index = json.load(gzip.open("results_ext/raw/paraA_index.json.gz", "rt"))
Phi = NormalDist()


def cands(idx, pairs):
    return [[pairs[h] if h else None for h in row] for row in idx]


def curve(wm, hu, det, floor, seed=0):
    """wm: [problem][candidate rec], hu: [problem][1 rec]. Returns {N: dict}."""
    rng = np.random.default_rng(seed)
    res = {}
    for N in NS:
        zw, zh, tk, npair = [], [], [], []
        for _ in range(B):
            ps = rng.choice(n, N, replace=False)
            rw = [wm[p][rng.integers(len(wm[p]))] for p in ps]
            gw = pool.pooled_counts(rw, det)
            gh = pool.pooled_counts([hu[p][0] for p in ps], det)
            zw.append(pool.z_of(*gw, floor))
            zh.append(pool.z_of(*gh, floor))
            tk.append(sum(r["ntok"] for r in rw if r is not None))
            npair.append(gw[1])
        zw, zh = np.array(zw), np.array(zh)
        thr = np.quantile(zh, 0.99)
        res[N] = dict(hu_mean=float(zh.mean()), hu_sd=float(zh.std()), med_tokens=float(np.median(tk)), med_pairs=float(np.median(npair)),
                      auroc=C.auroc(zw, zh), fpr4=float((zh > 4).mean()), tpr1=float((zw > thr).mean()), thr=float(thr), mean_zw=float(zw.mean()))
    a1 = res[1]["auroc"]
    for N in NS:
        res[N]["gauss"] = Phi.cdf(np.sqrt(N) * Phi.inv_cdf(min(max(a1, 1e-6), 1 - 1e-6)))
    return res


def null_band(wm, hu, det, floor, nperm=20, b=300, seed=1):
    """AUROC_N when the watermark label is exchanged at random between each problem's two texts (one fixed exchange per permutation).
    With 164 problems the pooled sets overlap, so a small chance difference between the two groups is resolved at large N and pushes
    AUROC far from 0.5; this band is what chance alone does. Returns {N: (2.5%, 97.5%)}."""
    rng = np.random.default_rng(seed)
    out = {N: [] for N in NS}
    for _ in range(nperm):
        sw = rng.random(n) < 0.5
        w2 = [[hu[p][0]] if sw[p] else wm[p] for p in range(n)]
        h2 = [[wm[p][0]] if sw[p] else hu[p] for p in range(n)]
        for N in NS:
            zw, zh = [], []
            for _ in range(b):
                ps = rng.choice(n, N, replace=False)
                zw.append(pool.z_of(*pool.pooled_counts([w2[p][rng.integers(len(w2[p]))] for p in ps], det), floor))
                zh.append(pool.z_of(*pool.pooled_counts([h2[p][0] for p in ps], det), floor))
            out[N].append(C.auroc(np.array(zw), np.array(zh)))
    return {N: tuple(np.percentile(v, [2.5, 97.5])) for N, v in out.items()}


def picks(cell, det, floor, kind):
    S = {a: core.matrix(cell, a, det, floor) for a in ("identity", "combo")}
    rob = np.minimum(S["identity"], S["combo"])
    if kind == "robust":
        return rob.argmax(1)
    L = np.array(json.load(open(f"results/raw/logprobs_{cell}.json"))) if cell != "knorm_d3.0" else None
    if L is None:
        L = np.full((n, 10), np.nan)
        for l in open(f"results_ext/raw/lp_{cell}.jsonl"):
            r = json.loads(l)
            L[int(r["id"].split("/")[1]), r["j"]] = r["lp"]
    keep = np.argsort(-L, 1)[:, :5]
    return np.array([keep[i][rob[i, keep[i]].argmax()] for i in range(n)])


def specs(floor):
    """(condition, method label, wm cands, human cands, det)"""
    out = []
    M = [("KGW d1", "kgw_d1.0", "kgw"), ("KGW d2", "kgw_d2.0", "kgw"), ("KGW d3", "kgw_d3.0", "kgw"), ("KGW-norm struct d3", "knorm_d3.0", "norm:struct")]
    for cond, name in (("clean", "identity"), ("combo", "combo")):
        hu = cands(main_index["human"][name], main_pairs)
        for lab, cell, det in M:
            allc = cands(main_index[cell][name], main_pairs)
            out.append((cond, f"{lab} unselected", allc, hu, det))
            for kind, kl in (("robust", "best-of-10 robust"), ("q", "best-of-10 quality+robust")):
                p = picks(cell, det, floor, kind)
                out.append((cond, f"{lab} {kl}", [[allc[i][p[i]]] for i in range(n)], hu, det))
    # paraphrase A (prompt A; K2 first samples, K2b robust5 picks, K2c five samples)
    huA = cands(paraA_index["human"], paraA_pairs)
    for lab, keys, det in (("KGW d2 (1 sample)", ["kgw_d2.0"], "kgw"), ("KGW d3 (1 sample)", ["kgw_d3.0"], "kgw"), ("KGW-norm struct d3 (1 sample)", ["knorm_d3.0"], "norm:struct"),
                           ("KGW d3 (5 samples, unselected)", [f"kgw_d3.0_{j}" for j in range(5)], "kgw"),
                           ("KGW-norm struct d3 (5 samples, unselected)", [f"knorm_d3.0_{j}" for j in range(5)], "norm:struct"),
                           ("KGW d2 robust5 pick", ["kgw2_robust"], "kgw"), ("KGW d3 robust5 pick", ["kgw3_robust"], "kgw"),
                           ("KGW-norm struct d3 robust5 pick", ["knormS3_robust"], "norm:struct")):
        wm = [[paraA_pairs[paraA_index[k][i][0]] if paraA_index[k][i][0] else None for k in keys] for i in range(n)]
        out.append(("paraphrase A", lab, wm, huA, det))
    # paraphrase B (held out; picks only)
    huB = cands(main_index["paraB/human"]["paraB"], main_pairs)
    for lab, key, det in (("KGW d3 first", "paraB/kgw_first", "kgw"), ("KGW d3 robust5 pick", "paraB/kgw_robust5", "kgw"), ("KGW d3 para5 pick", "paraB/kgw_para5", "kgw"),
                          ("KGW-norm struct d3 first", "paraB/knorm_first", "norm:struct"), ("KGW-norm struct d3 robust5 pick", "paraB/knorm_robust5", "norm:struct"),
                          ("KGW-norm struct d3 para5 pick", "paraB/knorm_para5", "norm:struct")):
        out.append(("paraphrase B", lab, cands(main_index[key]["paraB"], main_pairs), huB, det))
    return out


def main():
    allres, L = [], ["# M2: author-level pooled detection (HumanEval, OpenCoder-1.5B-Instruct, default key)\n",
                     "N functions from N distinct problems pooled into one z-test (green counts and distinct (context, token) pairs summed, repeated pairs counted once). 1000 draws per N for the "
                     "watermarked set and for the human set (the human solutions of the same N problems). AUROC is over the 1000 watermarked vs 1000 human pooled z; FPR is the share of human sets with z > 4; "
                     "TPR is at the empirical 1% FPR threshold of the human sets (z-threshold in the last column). `Gauss` = Phi(sqrt(N) Phi^-1(AUROC at N=1)), the prediction if pooling simply adds independent evidence. "
                     "Caveat: there are only 164 problems, so the sets for N >= 20 overlap heavily and the 1000 draws are far from independent; for N = 100 two draws share about 61 problems on average. "
                     "The values are point estimates over draws, not bootstrap intervals over problems. For the paraphrase conditions (floor 20) the `chance band` is the 2.5 to 97.5 percentile of AUROC when the watermark label is exchanged at random between each problem's two texts (20 exchanges, 300 draws each): an AUROC inside it is indistinguishable from chance at that N.\n"]
    for floor in (20, 5):
        L += [f"\n## Floor {floor}\n", "| condition | method | N | AUROC | Gauss | chance band (paraphrase only) | human z mean (sd over draws) | human FPR z>4 | TPR at 1% FPR | threshold | median tokens / distinct pairs |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for cond, lab, wm, hu, det in specs(floor):
            r = curve(wm, hu, det, floor)
            if cond.startswith("paraphrase") and floor == 20:
                for N, bd in null_band(wm, hu, det, floor).items():
                    r[N]["null_lo"], r[N]["null_hi"] = float(bd[0]), float(bd[1])
            allres.append(dict(floor=floor, cond=cond, method=lab, res={str(k): v for k, v in r.items()}))
            for N in NS:
                x = r[N]
                L.append(f"| {cond} | {lab} | {N} | {x['auroc']:.3f} | {x['gauss']:.3f} | {('[%.2f, %.2f]' % (x['null_lo'], x['null_hi'])) if 'null_lo' in x else ''} | {x['hu_mean']:+.2f} ({x['hu_sd']:.2f}) | {100 * x['fpr4']:.1f}% | {100 * x['tpr1']:.1f}% | {x['thr']:.2f} | {x['med_tokens']:.0f} / {x['med_pairs']:.0f} |")
            print(floor, cond, lab, " ".join(f"{r[N]['auroc']:.2f}" for N in NS), flush=True)
    open("results_ext/m2_pooled.md", "w").write("\n".join(L) + "\n")
    json.dump(allres, open("results_ext/m2_pooled.json", "w"))
    figure(allres)


def figure(allres):
    """2x2 panels, at most 5 series each; paraphrase panels shade each series' permutation chance band (2.5 to 97.5% of AUROC when the label is exchanged)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    want = {"clean": ["KGW d1 unselected", "KGW d1 best-of-10 robust", "KGW d3 unselected", "KGW d3 best-of-10 robust", "KGW-norm struct d3 unselected"],
            "combo": ["KGW d1 unselected", "KGW d1 best-of-10 robust", "KGW d3 unselected", "KGW d3 best-of-10 robust", "KGW-norm struct d3 unselected"],
            "paraphrase A": ["KGW d2 (1 sample)", "KGW d3 (1 sample)", "KGW d3 robust5 pick", "KGW-norm struct d3 (1 sample)", "KGW-norm struct d3 robust5 pick"],
            "paraphrase B": ["KGW d3 first", "KGW d3 robust5 pick", "KGW-norm struct d3 first", "KGW-norm struct d3 robust5 pick", "KGW-norm struct d3 para5 pick"]}
    title = {"clean": "clean", "combo": "combined attack", "paraphrase A": "paraphrase A (in-sample prompt)", "paraphrase B": "paraphrase B (held-out prompt)"}
    fig, ax = plt.subplots(2, 2, figsize=(8, 4.4), sharex=True)
    for a, cond in zip(ax.ravel(), want):
        rows = {r["method"]: r for r in allres if r["floor"] == 20 and r["cond"] == cond}
        for k, m in enumerate(want[cond]):
            r, c = rows[m], f"C{k}"
            a.plot(NS, [r["res"][str(N)]["auroc"] for N in NS], "o-", color=c, ms=3.5, lw=1.3, label=m)
        if cond.startswith("paraphrase"):  # one grey band: the mean of the series' own bands (they differ by < 0.1 at every N)
            lo = [np.mean([rows[m]["res"][str(N)]["null_lo"] for m in want[cond]]) for N in NS]
            hi = [np.mean([rows[m]["res"][str(N)]["null_hi"] for m in want[cond]]) for N in NS]
            a.fill_between(NS, lo, hi, color="grey", alpha=0.22, lw=0, zorder=0)
        a.set_xscale("log")
        a.set_title(title[cond], fontsize=9)
        a.axhline(0.5, color="grey", lw=0.6, ls="--")
        h, l = a.get_legend_handles_labels()
        if cond.startswith("paraphrase"):
            h.append(Patch(color="grey", alpha=0.3))
            l.append("chance band (label exchanged)")
        a.legend(h, l, frameon=cond.startswith("paraphrase"), framealpha=0.9, edgecolor="none", fontsize=6.3, loc="lower right")
        a.set_ylim(0.0 if cond.startswith("paraphrase") else 0.5, 1.02)
        a.tick_params(labelsize=8)
    for a in ax[1]:
        a.set_xlabel("functions pooled N", fontsize=9)
    for a in ax[:, 0]:
        a.set_ylabel("AUROC vs pooled human sets", fontsize=9)
    fig.tight_layout()
    fig.savefig("results_ext/fig_m2_pooled.png", dpi=170)


if __name__ == "__main__":
    main()
