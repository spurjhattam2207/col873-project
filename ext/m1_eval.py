"""M1: entropy-weighted detection (EWD) vs plain z on the same generations.

Primary variant, fixed before looking at any AUROC: Shannon entropy of the generator's next-token distribution, computed on the
scored code alone (no prompt). Everything else (spike entropy, proxy model, with-prompt upper bound) is secondary.
usage: python -m ext.m1_eval   (writes results_ext/m1_ewd_floor{20,5}.md, m1_variants.md, fig_m1_frontier.png)
"""
import json

import numpy as np

from ext import common as C, core

ENT = {}
for src, f in (("gen", "m1_gen"), ("proxy", "m1_proxy")):
    ENT[src] = {r["h"]: r for r in C.read_gz(f"results_ext/raw/{f}.jsonl.gz")}
VARIANTS = {"plain": None,
            "EWD, generator, Shannon (primary)": ("gen", "H"),
            "EWD, generator, spike": ("gen", "SE"),
            "EWD, proxy codegen-350M, Shannon": ("proxy", "H"),
            "EWD, proxy codegen-350M, spike": ("proxy", "SE"),
            "with prompt (upper bound), Shannon": ("gen", "Hp"),
            "with prompt (upper bound), spike": ("gen", "SEp"),
            "released-EWD style: spike, min-shifted, with prompt": ("gen", "SEp", "min"),
            "spike, min-shifted, no prompt": ("gen", "SE", "min")}
PRIMARY = "EWD, generator, Shannon (primary)"
METHODS = [("kgw_d1.0", "kgw"), ("kgw_d2.0", "kgw"), ("kgw_d3.0", "kgw"), ("knorm_d3.0", "norm:struct"), ("knorm_d3.0", "norm:all")]
COND = ["identity", "black", "rename", "strip", "combo"]
n = 164
pairs, index = core.load()
idxs = core.boot_idx()


def zfun(var, det, floor):
    src = VARIANTS[var]
    if src is None:
        return lambda h, rec: core.z_plain(rec, det, floor)

    def f(h, rec):
        arr = ENT[src[0]].get(h)
        if arr is None:
            return float("nan")
        w = np.asarray(arr[src[1]], float)
        if len(src) > 2 and len(w):
            w = w - w.min()  # the released EWD detector subtracts the minimum spike entropy of the scored text
        k = int(rec[det][2].max()) + 1 if len(rec[det][2]) else 0
        if len(w) < k:
            w = np.concatenate([w, np.full(k - len(w), w.mean() if len(w) else 1.0)])
        return core.z_w(rec, det, w, floor)
    return f


def mat(setname, cond, det, var, floor):
    return core.matrix(setname, cond, det, floor, zfun(var, det, floor))


def picks_of(cell, det, floor, kind, var="plain"):
    S = {a: mat(cell, a, det, var, floor) for a in ("identity", "combo")}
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


def rows_for(floor, var_list):
    """yield (method label, condition, {var: (pos list, neg array)})"""
    out = []
    for cell, det in METHODS:
        for sel in ("unselected", "robust", "quality+robust"):
            p = None if sel == "unselected" else picks_of(cell, det, floor, "robust" if sel == "robust" else "q")
            label = f"{cell} {det} {sel}"
            for cond in COND:
                d = {}
                for v in var_list:
                    M = mat(cell, cond, det, v, floor)
                    pos = [M[i] for i in range(n)] if p is None else [M[i, p[i]] for i in range(n)]
                    neg = mat("human", cond, det, v, floor)[:, 0]
                    d[v] = (pos, neg)
                out.append((label, cond, d))
            if cell in ("kgw_d3.0", "knorm_d3.0") and sel == "unselected":
                pk = "kgw" if cell.startswith("kgw") else "knorm"
                for key in ("first", "robust5"):
                    d = {}
                    for v in var_list:
                        P = core.matrix(f"paraB/{pk}_{key}", "paraB", det, floor, zfun(v, det, floor))[:, 0]
                        N_ = core.matrix("paraB/human", "paraB", det, floor, zfun(v, det, floor))[:, 0]
                        d[v] = ([P[i] for i in range(n)], N_)
                    out.append((f"{cell} {det} {key} (report picks)", "paraphrase B", d))
    return out


def fmt(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def main():
    for floor in (20, 5):
        rows = rows_for(floor, list(VARIANTS))
        L = [f"# M1: entropy-weighted detection vs plain z, floor {floor}\n",
             "Same generations, same distinct (context, token) pairs, same key; only the per-token weight differs. EWD primary = Shannon entropy of the "
             "generator's next-token distribution on the scored code alone (no prompt), chosen before any AUROC was computed. Entropies are recomputed on every attacked text. "
             "AUROC vs human solutions put through the same attack, 95% CI by bootstrap over problems (1000 resamples, seed 0); the difference is paired "
             "(same resamples). Human FPR is the share of human solutions with z > 4 under that weighting. `robust` and `quality+robust` picks are chosen with the plain z.\n",
             "| method | condition | plain AUROC | EWD AUROC | EWD minus plain | FPR plain | FPR EWD |", "| --- | --- | --- | --- | --- | --- | --- |"]
        V = []
        for label, cond, d in rows:
            (pp, pn), (ep, en) = d["plain"], d[PRIMARY]
            if np.isnan(np.concatenate([np.atleast_1d(x) for x in ep])).any() or np.isnan(en).any():
                continue
            a = core.auroc_ci(pp, pn, idxs)
            b = core.auroc_ci(ep, en, idxs)
            df = [C.auroc(np.concatenate([np.atleast_1d(ep[i]) for i in ix]), en[ix]) - C.auroc(np.concatenate([np.atleast_1d(pp[i]) for i in ix]), pn[ix]) for ix in idxs]
            lo, hi = np.percentile(df, [2.5, 97.5])
            L.append(f"| {label} | {cond} | {fmt(a)} | {fmt(b)} | {b[0] - a[0]:+.3f} [{lo:+.3f}, {hi:+.3f}] | {100 * core.human_fpr(pn):.1f}% | {100 * core.human_fpr(en):.1f}% |")
            V.append((label, cond, d))
        open(f"results_ext/m1_ewd_floor{floor}.md", "w").write("\n".join(L) + "\n")
        # variants table: unselected cells, clean and combo
        W = [f"# M1 variants, floor {floor} (AUROC vs human; human FPR at z > 4 in brackets)\n",
             "| method | condition | " + " | ".join(VARIANTS) + " |", "| --- | --- | " + " | ".join("---" for _ in VARIANTS) + " |"]
        for label, cond, d in V:
            if "unselected" in label and cond in ("identity", "combo"):
                cells = []
                for v in VARIANTS:
                    pos, neg = d[v]
                    cells.append(f"{C.auroc(np.concatenate([np.atleast_1d(x) for x in pos]), neg):.3f} ({100 * core.human_fpr(neg):.0f}%)")
                W.append(f"| {label} | {cond} | " + " | ".join(cells) + " |")
        open(f"results_ext/m1_variants_floor{floor}.md", "w").write("\n".join(W) + "\n")
        print("floor", floor, "rows", len(V))
    figure()


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    floor = 5
    pass1 = {c: 100 * np.mean(C.k1_cell(c)["passed"]) for c, _ in METHODS}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    for a, cond, title in ((ax[0], "identity", "clean"), (ax[1], "combo", "combined attack")):
        for var, col, lab in (("plain", "grey", "plain z"), (PRIMARY, "tab:blue", "EWD, generator entropy"), ("EWD, proxy codegen-350M, Shannon", "tab:orange", "EWD, proxy entropy")):
            xs, ys = [], []
            for cell in ("kgw_d1.0", "kgw_d2.0", "kgw_d3.0"):
                M = mat(cell, cond, "kgw", var, floor)
                neg = mat("human", cond, "kgw", var, floor)[:, 0]
                xs.append(pass1[cell])
                ys.append(C.auroc(M.ravel(), neg))
            a.plot(xs, ys, "o-", color=col, label=f"KGW {lab}")
        a.set_title(title)
        a.set_xlabel("pass@1 (HumanEval)")
        a.axhline(0.5, color="lightgrey", lw=0.6, ls="--")
    ax[0].set_ylabel("AUROC vs human (floor 5)")
    ax[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig("results_ext/fig_m1_frontier.png", dpi=160)


if __name__ == "__main__":
    main()
