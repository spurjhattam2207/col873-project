"""Selection without a watermark (WaterMax-style, delta = 0, whole responses): score the 10 unwatermarked OpenCoder samples per
problem with the KGW detector (default key) and deliver the max-z pick or the robust pick (max of min(z_clean, z_combo)), k = 3, 5, 10.
Compared with KGW d1 unselected and its robust pick. AUROC vs human with bootstrap over problems, human FPR z>4, TPR at the empirical 1% FPR.
usage: python -m ext.sel0 > results_ext/sel0.md
"""
import gzip
import json

import numpy as np
from transformers import AutoTokenizer

from ext import common as C, core, ewd

n = 164
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
btexts = {r["h"]: r["body"] for r in C.read_gz("results_ext/raw/cv_base_texts.jsonl.gz")}
bidx = json.load(gzip.open("results_ext/raw/cv_base_index.json.gz", "rt"))
_g = {}


def counts(h):
    if h not in _g:
        pr = ewd.kgw_pairs(tok.encode(btexts[h], add_special_tokens=False))
        _g[h] = (sum(p[1] for p in pr), len(pr))
    return _g[h]


def zb(a, floor):
    return np.array([[ewd.z_plain(*counts(h)) if h and counts(h)[1] >= floor else 0.0 for h in row] for row in bidx[a]])


def pick(S, kind, k):
    if kind == "first":
        return np.zeros(n, int)
    s = S["identity"][:, :k] if kind == "max z" else np.minimum(S["identity"], S["combo"])[:, :k]
    return s.argmax(1)


def main():
    idxs = core.boot_idx()
    passed = {c: np.array(C.k1_cell(c)["passed"], float) for c in ("base", "kgw_d1.0")}
    print("# Selection without a watermark (delta = 0) vs KGW d1\n")
    print("OpenCoder-1.5B-Instruct, HumanEval, 10 samples per problem, default key. `base` = unwatermarked samples scored with the KGW detector; "
          "selection uses only the samples' own z (no tests). AUROC vs human solutions, 95% bootstrap over problems; human FPR at z > 4; TPR at the 1% FPR threshold of human z.\n")
    for floor in (20, 5):
        hu = {a: core.matrix("human", a, "kgw", floor)[:, 0] for a in ("identity", "combo")}
        print(f"\n## Floor {floor}\n")
        print(f"Human FPR at z>4: clean {100 * core.human_fpr(hu['identity']):.1f}%, combo {100 * core.human_fpr(hu['combo']):.1f}%\n")
        print("| set | selection | k | pass@1 | clean AUROC | combo AUROC | TPR@1%FPR clean | TPR@1%FPR combo |\n|---|---|---|---|---|---|---|---|")
        for cell, S in (("base (delta 0)", {a: zb(a, floor) for a in ("identity", "combo")}),
                        ("KGW d1", {a: core.matrix("kgw_d1.0", a, "kgw", floor) for a in ("identity", "combo")})):
            pc = passed["base" if cell.startswith("base") else "kgw_d1.0"]
            rows = [("unselected", 10, None)] + [(kd, k, pick(S, kd, k)) for kd in ("max z", "robust") for k in (3, 5, 10)]
            for kd, k, p in rows:
                if p is None:
                    pos = {a: S[a] for a in S}
                    p1 = 100 * pc.mean()
                else:
                    pos = {a: S[a][np.arange(n), p] for a in S}
                    p1 = 100 * pc[np.arange(n), p].mean()
                cells = []
                for a in ("identity", "combo"):
                    pt, lo, hi = core.auroc_ci(list(pos[a]), hu[a], idxs)
                    cells.append(f"{pt:.3f} [{lo:.3f}, {hi:.3f}]")
                tpr = [100 * (np.ravel(pos[a]) > np.quantile(hu[a], 0.99)).mean() for a in ("identity", "combo")]
                print(f"| {cell} | {kd} | {k} | {p1:.1f} | {cells[0]} | {cells[1]} | {tpr[0]:.1f}% | {tpr[1]:.1f}% |")


def paired():
    """base robust pick (k=10) minus KGW d1 unselected and minus KGW d1 robust pick, paired bootstrap over problems."""
    idxs = core.boot_idx()
    passed = {c: np.array(C.k1_cell(c)["passed"], float) for c in ("base", "kgw_d1.0")}
    print("\n## Paired differences (bootstrap over problems, 1000 resamples)\n")
    print("| floor | comparison | pass@1 | clean AUROC | combo AUROC |\n|---|---|---|---|---|")
    for floor in (20, 5):
        hu = {a: core.matrix("human", a, "kgw", floor)[:, 0] for a in ("identity", "combo")}
        B = {a: zb(a, floor) for a in ("identity", "combo")}
        K = {a: core.matrix("kgw_d1.0", a, "kgw", floor) for a in ("identity", "combo")}
        pb, pk = pick(B, "robust", 10), pick(K, "robust", 10)
        A = {a: B[a][np.arange(n), pb] for a in B}
        for lab, other, p1o in (("base robust k=10 - KGW d1 unselected", {a: K[a] for a in K}, passed["kgw_d1.0"].mean(1)),
                                ("base robust k=10 - KGW d1 robust k=10", {a: K[a][np.arange(n), pk][:, None] for a in K}, passed["kgw_d1.0"][np.arange(n), pk])):
            p1a = passed["base"][np.arange(n), pb]
            d1 = [100 * (p1a[ix].mean() - p1o[ix].mean()) for ix in idxs]
            cells = [f"{100 * (p1a.mean() - p1o.mean()):+.1f} [{np.percentile(d1, 2.5):+.1f}, {np.percentile(d1, 97.5):+.1f}]"]
            for a in ("identity", "combo"):
                f = lambda ix: C.auroc(A[a][ix], hu[a][ix]) - C.auroc(np.concatenate([np.atleast_1d(other[a][i]) for i in ix]), hu[a][ix])
                pt = f(np.arange(n)); bs = [f(ix) for ix in idxs]
                cells.append(f"{pt:+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
            print(f"| {floor} | {lab} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
    paired()
