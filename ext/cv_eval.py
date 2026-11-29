"""Model-aware KGW detector (control variate): z_cv = sum(x - G) / sqrt(sum G (1 - G)) over the distinct scored pairs, where x is the
green flag and G the unbiased generator's green mass at that position (top-64 probabilities, rest of the mass counted at gamma).
For any text not generated with the key, E_key[x - G] = 0 whatever G is, so a wrong G (no prompt, proxy) costs power, not validity.
Per function: AUROC vs human for plain z, z_cv without the prompt and with it (paired bootstrap over problems), human FPR z > 4.
Pooled (author level): N = 5, 20, 100 functions, plain vs z_cv, with a 100-key permutation null (TPR at p <= 0.01, human FPR at p <= 0.01).
usage: python -m ext.cv_eval > results_ext/cv_detect.md
"""
import gzip
import json
import sys

import numpy as np

from ext import common as C, core, m2

KEY = 15485863
P = 2147483647


def mix(x):
    x = (x * 1103515245 + 12345) % P
    x = (x * x + 0x9E3779B) % P
    return (x * 69069 + 1) % P


def green(prev, t, key):
    """vectorised kgw green test (same as ext.m2_keys.green, checked there against ewd.kgw_pairs)."""
    seed = mix((int(key) % P) + prev + 1)
    return (mix(mix(t * 7919 + seed) + seed) % 100003) < 50001
G0 = 0.5
n = 164
FLOORS = (20, 5)
NKEY = 100
pairs, index = core.load()


def load_topk():
    z = np.load("results_ext/raw/cv_topk.npz", allow_pickle=True)
    return {k: (ix, pv.astype(np.float64), ids) for k, ix, pv, ids in zip(z["keys"], z["ix"], z["pv"], z["ids"])}


TK = load_topk()
_base_pairs = {}


def base_rec(h):
    """kgw pair record (pid-like codes, green, idx) for a base text, computed like ext.pairs (codes instead of global ids)."""
    if h not in _base_pairs:
        ids = TK[f"{h}|np"][2]
        a = np.asarray(ids, np.int64)
        code = a[:-1] * 131072 + a[1:]
        _, first = np.unique(code, return_index=True)
        first = np.sort(first)
        idx = first + 1
        _base_pairs[h] = (code[first], green(a[first], a[first + 1], KEY), idx)
    return _base_pairs[h]


def rec_of(h, base=False):
    if base:
        return base_rec(h)
    pid, g, idx = pairs[h]["kgw"]
    ids = TK[f"{h}|np"][2]
    a = np.asarray(ids, np.int64)
    ok = idx < len(a)
    # pair code (prev, token) so pooled dedupe works across the base and main caches alike
    code = np.where(ok, a[np.minimum(idx - 1, len(a) - 1)] * 131072 + a[np.minimum(idx, len(a) - 1)], -1 - pid.astype(np.int64))
    return code, g, idx


def gmass(h, tag, idx, key):
    """green mass at body positions idx under key."""
    ix, pv, ids = TK[f"{h}|{tag}"]
    out = np.full(len(idx), G0)
    ok = idx < len(ids)
    j = idx[ok]
    if len(j):
        prev = np.asarray(ids, np.int64)[j - 1][:, None]
        gm = green(prev, ix[j].astype(np.int64), key)
        out[ok] = (pv[j] * gm).sum(1) + G0 * (1 - pv[j].sum(1))
    return out


def per_text(h, tag, key=KEY, base=False):
    """(d = x - G, v = G(1-G), x - 0.5) per scored pair."""
    code, g, idx = rec_of(h, base)
    if key != KEY:
        ids = np.asarray(TK[f"{h}|np"][2], np.int64)
        ok = idx < len(ids)
        g = g.copy().astype(bool)
        g[ok] = green(ids[idx[ok] - 1], ids[idx[ok]], key)
    G = gmass(h, tag, idx, key) if tag else np.full(len(idx), G0)
    return code, g.astype(float) - G, G * (1 - G)


def zstat(d, v, floor):
    return float(d.sum() / np.sqrt(v.sum())) if len(d) >= floor and v.sum() > 0 else 0.0


def matrix(sets, tag, floor, base=False):
    return np.array([[zstat(*per_text(h, tag, base=base)[1:], floor) if h else 0.0 for h in row] for row in sets])


def per_function():
    idxs = core.boot_idx()
    bidx = json.load(gzip.open("results_ext/raw/cv_base_index.json.gz", "rt"))
    print("# Model-aware KGW detector (control variate)\n")
    print("z_cv = sum(x - G) / sqrt(sum G(1-G)) over the distinct scored pairs; G = green mass of the unbiased OpenCoder-1.5B-Instruct "
          "next-token distribution (top 64, remainder at gamma). `no prompt`: context = BOS + scored body; `prompt`: the function signature and docstring "
          "(part of the delivered file) before the body. Plain = the report's z. AUROC vs human, 95% bootstrap over problems; differences paired.\n")
    for floor in FLOORS:
        print(f"\n## Per function, floor {floor}\n")
        print("| set | text | plain | z_cv no prompt | z_cv prompt | cv(np) - plain | cv(p) - plain | human FPR z>4 plain / np / p |\n|---|---|---|---|---|---|---|---|")
        for a in ("identity", "combo"):
            hu = {t: matrix(index["human"][a], t, floor)[:, 0] for t in (None, "np", "p")}
            sets = [(c, index[c][a], False) for c in ("kgw_d1.0", "kgw_d2.0", "kgw_d3.0")] + [("unwatermarked", bidx[a], True)]
            for c in ("kgw_d1.0", "kgw_d3.0"):
                pk = m2.picks(c, "kgw", 5, "robust")
                sets.append((c + " best-of-10 robust", [[index[c][a][i][pk[i]]] for i in range(n)], False))
            for lab, S, base in sets:
                M = {t: matrix(S, t, floor, base) for t in (None, "np", "p")}
                au = {t: core.auroc_ci(list(M[t]), hu[t], idxs) for t in M}
                dif = {}
                for t in ("np", "p"):
                    bs = [C.auroc(np.concatenate([np.atleast_1d(M[t][i]) for i in ix]), hu[t][ix]) -
                          C.auroc(np.concatenate([np.atleast_1d(M[None][i]) for i in ix]), hu[None][ix]) for ix in idxs]
                    dif[t] = (au[t][0] - au[None][0], *np.percentile(bs, [2.5, 97.5]))
                fpr = " / ".join(f"{100 * core.human_fpr(hu[t]):.1f}%" for t in (None, "np", "p"))
                f = lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"
                g = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
                print(f"| {lab} | {a} | {f(au[None])} | {f(au['np'])} | {f(au['p'])} | {g(dif['np'])} | {g(dif['p'])} | {fpr} |", flush=True)


def pooled(B=200, NS=(5, 20, 100), floor=20):
    """identity text; per text and key precompute (code, d, v) so a pooled set is a union over codes."""
    bidx = json.load(gzip.open("results_ext/raw/cv_base_index.json.gz", "rt"))
    rng = np.random.default_rng(0)
    keys = [KEY] + list(rng.integers(1, 2 ** 31 - 1, NKEY))
    sets = {"human": ([[r[0]] for r in index["human"]["identity"]], False), "unwatermarked": (bidx["identity"], True)}
    for c in ("kgw_d1.0", "kgw_d2.0", "kgw_d3.0"):
        sets[c] = (index[c]["identity"], False)
    for c in ("kgw_d1.0", "kgw_d3.0"):
        pk = m2.picks(c, "kgw", 5, "robust")
        sets[c + " best-of-10 robust"] = ([[index[c]["identity"][i][pk[i]]] for i in range(n)], False)
    cache = {}

    def pre(h, base, tag):
        if (h, tag) not in cache:
            rows = [per_text(h, tag, k, base) for k in keys]
            cache[(h, tag)] = (rows[0][0], np.stack([r[1] for r in rows]), np.stack([r[2] for r in rows]))
        return cache[(h, tag)]

    def pooled_z(hs, base, tag):
        parts = [pre(h, base, tag) for h in hs if h]
        if not parts:
            return np.zeros(len(keys))
        code = np.concatenate([p[0] for p in parts])
        _, first = np.unique(code, return_index=True)
        d = np.concatenate([p[1] for p in parts], 1)[:, first]
        v = np.concatenate([p[2] for p in parts], 1)[:, first]
        return d.sum(1) / np.sqrt(v.sum(1)) if len(first) >= floor else np.zeros(len(keys))

    print(f"\n## Pooled (author level), clean text, floor {floor}, {B} draws per N, {NKEY}-key permutation null\n")
    print("`AUROC` vs the human sets under the default key; `AUROC vs key null` vs the human pooled z under the random keys; "
          "`TPR p<=0.01` = share of sets whose default-key z exceeds that of all but 1% of the random keys (min p = 1/101).\n")
    print("| N | set | stat | AUROC | AUROC vs key null | TPR p<=0.01 | human mean / SD over keys | human FPR p<=0.01 |\n|---|---|---|---|---|---|---|---|")
    for N in NS:
        res = {}
        draws = [rng.choice(n, N, replace=False) for _ in range(B)]
        for s, (S, base) in sets.items():
            for tag in (None, "np", "p"):
                Z = np.array([pooled_z([S[p][rng.integers(len(S[p]))] for p in ps], base, tag) for ps in draws])
                res[(s, tag)] = Z
        for tag, nm in ((None, "plain"), ("np", "z_cv no prompt"), ("p", "z_cv prompt")):
            H = res[("human", tag)]
            hp = (1 + (H[:, 1:] >= H[:, :1]).sum(1)) / (NKEY + 1)
            for s in sets:
                if s == "human":
                    continue
                Z = res[(s, tag)]
                p = (1 + (Z[:, 1:] >= Z[:, :1]).sum(1)) / (NKEY + 1)
                print(f"| {N} | {s} | {nm} | {C.auroc(Z[:, 0], H[:, 0]):.3f} | {C.auroc(Z[:, 0], H[:, 1:].ravel()):.3f} | {100 * (p <= 0.01).mean():.1f}% | "
                      f"{H[:, 1:].mean():+.2f} / {H[:, 1:].std():.2f} | {100 * (hp <= 0.01).mean():.1f}% |", flush=True)


if __name__ == "__main__":
    if "pooled" not in sys.argv:
        per_function()
    if "perfn" not in sys.argv:
        pooled()
