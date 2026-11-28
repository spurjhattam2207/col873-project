"""M2 null across keys. The pooled human z was checked only under the default key; here the same pooled sets are scored under 200 random keys.
Texts are tokenised once; a pooled set is the union of distinct (prev token, token) pairs of N functions, key-independent, so each key only
re-evaluates the green hash over that union (vectorised copy of kgw._mix, checked against ewd.kgw_pairs below).
For each N in NS and B draws of N distinct problems:
  human set (the human solutions), unwatermarked OpenCoder set (one 'base' sample per problem), watermarked sets (KGW d1..d3 unselected, one random sample per problem;
  d1 and d3 best-of-10 robust picks).
Reports: mean / SD of the human pooled z across keys and the share above 4; the default key against that spread; and the key-permutation calibration
z_cal = (z_default - mean_keys) / sd_keys of the same texts, with AUROC wm vs human, human FPR at z_cal > 4 and at empirical p <= 0.01, TPR at p <= 0.01.
Clean text only, floor 20. usage: python -m ext.m2_keys   (writes results_ext/m2_keys.md / .json)
"""
import json
import sys
import time

import numpy as np
from transformers import AutoTokenizer

from ext import common as C, core, ewd, m2
from src import evalgen

P = 2147483647
NS = [5, 20, 100]
B = int(sys.argv[1]) if len(sys.argv) > 1 else 300
NKEY = 200
FLOOR = 20
KEY = 15485863
n = 164
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)


def mix(x):
    x = (x * 1103515245 + 12345) % P
    x = (x * x + 0x9E3779B) % P
    return (x * 69069 + 1) % P


def green(prev, t, key):
    seed = mix((key % P) + prev + 1)
    return (mix(mix(t * 7919 + seed) + seed) % 100003) < 50001


def codes(ids):
    """distinct (prev, token) codes of one text, in the order the detector sees them."""
    a = np.asarray(ids, np.int64)
    if len(a) < 2:
        return np.zeros(0, np.int64)
    return np.unique(a[:-1] * 131072 + a[1:])


# vectorised hash against the shipped detector
_ids = tok.encode("def f(x):\n    return x + 1\n    for i in range(10):\n        x += i\n", add_special_tokens=False)
_pr = ewd.kgw_pairs(_ids)
_c = np.array([p[0][0][0] * 131072 + p[0][1] for p in _pr], np.int64)
assert (green(_c // 131072, _c % 131072, KEY) == np.array([p[1] for p in _pr])).all()


def z(green_cnt, m):
    return (green_cnt - m / 2) / np.sqrt(m / 4) if m >= FLOOR else 0.0


def pooled(cs, keys):
    """cs: list of code arrays -> (z under every key, z under the default key)."""
    u = np.unique(np.concatenate(cs)) if cs else np.zeros(0, np.int64)
    prev, t = u // 131072, u % 131072
    m = len(u)
    zd = z(green(prev, t, KEY).sum(), m)
    zk = np.array([z(green(prev, t, k).sum(), m) for k in keys])
    return zd, zk


def main():
    t0 = time.time()
    pairs, index = core.load()
    texts = {r["h"]: r["body"] for r in C.read_gz("results_ext/raw/texts.jsonl.gz")}
    tcache = {}

    def codes_of(h):
        if h is None:
            return np.zeros(0, np.int64)
        if h not in tcache:
            tcache[h] = codes(tok.encode(texts[h], add_special_tokens=False))
        return tcache[h]

    probs = C.probs()
    hu = [codes_of(r[0]) for r in index["human"]["identity"]]
    base = []
    for p, comps in zip(probs, C.k1_cell("base")["gens"]):
        row = []
        for c in comps:
            sp = C.split_program(evalgen.code_only("humaneval", p, c), p["entry"])
            row.append(codes(tok.encode(sp[1], add_special_tokens=False)) if sp else np.zeros(0, np.int64))
        base.append(row)
    wm = {}
    for lab, cell in (("KGW d1", "kgw_d1.0"), ("KGW d2", "kgw_d2.0"), ("KGW d3", "kgw_d3.0")):
        wm[lab] = [[codes_of(h) for h in row] for row in index[cell]["identity"]]
        if lab != "KGW d2":
            pk = m2.picks(cell, "kgw", FLOOR, "robust")
            wm[lab + " best-of-10 robust"] = [[wm[lab][i][pk[i]]] for i in range(n)]
    print("texts ready", round(time.time() - t0), "s", flush=True)
    rng = np.random.default_rng(0)
    keys = rng.integers(1, 2 ** 31 - 1, NKEY)
    sets = {"human": [[x] for x in hu], "OpenCoder unwatermarked": base, **wm}
    out = {}
    for N in NS:
        zs = {k: [] for k in sets}  # (z_default, z_keys)
        for _ in range(B):
            ps = rng.choice(n, N, replace=False)
            for k, S in sets.items():
                zs[k].append(pooled([S[p][rng.integers(len(S[p]))] for p in ps], keys))
        out[N] = zs
        print("N", N, round(time.time() - t0), "s", flush=True)
    L = ["# M2 null across keys (HumanEval, OpenCoder-1.5B-Instruct, clean text, floor 20)\n",
         f"For N in {NS}, {B} draws of N distinct problems, each pooled set scored under the default key and under {NKEY} random keys (same texts). "
         "`z_cal` = (z under the default key minus the mean over the random keys) / SD over the random keys, per pooled set. `p` = (1 + number of random keys with z >= the default-key z) / 201.\n",
         "## Human pooled z across keys\n",
         "| N | mean over draws and keys | SD over keys (mean of per-set SD) | SD overall | share z>4 over keys | default-key mean | default-key share z>4 | 2.5-97.5% of per-set key mean |", "|---|---|---|---|---|---|---|---|"]
    res = {}
    for N in NS:
        zd = np.array([a for a, _ in out[N]["human"]])
        zk = np.array([b for _, b in out[N]["human"]])
        mk, sk = zk.mean(1), zk.std(1)
        lo, hi = np.percentile(mk, [2.5, 97.5])
        res[N] = dict(hu_key_mean=float(zk.mean()), hu_key_sd_within=float(sk.mean()), hu_key_sd_all=float(zk.std()), hu_key_gt4=float((zk > 4).mean()),
                      hu_def_mean=float(zd.mean()), hu_def_gt4=float((zd > 4).mean()), set_mean_lo=float(lo), set_mean_hi=float(hi))
        L.append(f"| {N} | {zk.mean():+.2f} | {sk.mean():.2f} | {zk.std():.2f} | {100 * (zk > 4).mean():.2f}% | {zd.mean():+.2f} | {100 * (zd > 4).mean():.2f}% | [{lo:+.2f}, {hi:+.2f}] |")
    L += ["\n## Calibration with the key-permutation null\n",
          "AUROC and FPR are against the human pooled sets of the same draws (default key) unless stated. `AUROC vs human under random keys` compares the default-key z of the set with the human pooled z under the 200 random keys (60000 values per N), i.e. against a human null that does not carry the default key's red shift. raw = default-key z with the fixed-key threshold (z > 4); cal = z_cal with the same threshold; perm = empirical p <= 0.01 (human FPR is the share of human sets with p <= 0.01). TPR is at that p <= 0.01.\n",
          "| N | set | AUROC raw | AUROC cal | AUROC vs human under random keys | FPR raw z>4 | FPR cal z_cal>4 | FPR perm p<=0.01 | TPR perm p<=0.01 | TPR raw z>4 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for N in NS:
        def cal(k):
            zd = np.array([a for a, _ in out[N][k]])
            zk = np.array([b for _, b in out[N][k]])
            zc = (zd - zk.mean(1)) / np.maximum(zk.std(1), 1e-9)
            p = (1 + (zk >= zd[:, None]).sum(1)) / (NKEY + 1)
            return zd, zc, p
        hd, hc, hp = cal("human")
        hk_all = np.array([b for _, b in out[N]["human"]]).ravel()
        for k in sets:
            if k == "human":
                continue
            wd, wc, wp = cal(k)
            res.setdefault(N, {})[k] = dict(auc_raw=C.auroc(wd, hd), auc_cal=C.auroc(wc, hc), fpr_raw=float((hd > 4).mean()), fpr_cal=float((hc > 4).mean()),
                                            fpr_perm=float((hp <= 0.01).mean()), tpr_perm=float((wp <= 0.01).mean()), tpr_raw=float((wd > 4).mean()),
                                            auc_hk=C.auroc(wd, hk_all))
            r = res[N][k]
            L.append(f"| {N} | {k} | {r['auc_raw']:.3f} | {r['auc_cal']:.3f} | {r['auc_hk']:.3f} | {100 * r['fpr_raw']:.1f}% | {100 * r['fpr_cal']:.1f}% | {100 * r['fpr_perm']:.1f}% | {100 * r['tpr_perm']:.1f}% | {100 * r['tpr_raw']:.1f}% |")
    L += ["\n## AUROC against human sets under wrong keys (the control that does not depend on the default key)\n",
          "For each of the 200 random keys the AUROC of a set against the human sets of the same draws, using that key for both. Texts generated with the default key score at chance under another key, so this is the null of the AUROC itself; the default-key AUROC is the value in the table above. For `OpenCoder unwatermarked` no key is special: the spread is what a model-versus-human difference of the pair sets alone produces.\n",
          "| N | set | default-key AUROC | mean over random keys | 2.5-97.5% over keys | share of keys with AUROC >= default |", "|---|---|---|---|---|---|"]
    for N in NS:
        hk = np.array([b for _, b in out[N]["human"]])
        hd = np.array([a for a, _ in out[N]["human"]])
        for k in sets:
            if k == "human":
                continue
            wk = np.array([b for _, b in out[N][k]])
            wd = np.array([a for a, _ in out[N][k]])
            au = np.array([C.auroc(wk[:, j], hk[:, j]) for j in range(NKEY)])
            ad = C.auroc(wd, hd)
            lo, hi = np.percentile(au, [2.5, 97.5])
            res[N][k].update(auc_keys_mean=float(au.mean()), auc_keys_lo=float(lo), auc_keys_hi=float(hi), auc_keys_ge=float((au >= ad).mean()))
            L.append(f"| {N} | {k} | {ad:.3f} | {au.mean():.3f} | [{lo:.3f}, {hi:.3f}] | {100 * (au >= ad).mean():.1f}% |")
    L.append("\nRows `OpenCoder unwatermarked` are the negative control: their TPR columns are false positive rates of unwatermarked model text, and AUROC near 0.5 means the pooled test cannot tell it from human code (draws overlap heavily at large N, so values far from 0.5 are expected to come with a wide spread).\n")
    open("results_ext/m2_keys.md", "w").write("\n".join(L) + "\n")
    json.dump(res, open("results_ext/m2_keys.json", "w"))
    print("\n".join(L))


if __name__ == "__main__":
    main()
