"""Score tables from the cached pairs: plain z, weighted z, AUROC with bootstrap over problems."""
import gzip
import json
import pickle

import numpy as np

from ext import common as C, ewd

_cache = {}


def load():
    if not _cache:
        _cache["pairs"] = pickle.load(gzip.open("results_ext/raw/pairs.pkl.gz", "rb"))
        _cache["index"] = json.load(gzip.open("results_ext/raw/index.json.gz", "rt"))
    return _cache["pairs"], _cache["index"]


def z_plain(rec, det, floor):
    _, g, _ = rec[det]
    return ewd.z_plain(int(g.sum()), len(g)) if len(g) >= floor else 0.0


def z_w(rec, det, w, floor):
    """Weighted z; w is the per-token weight array of the text (None -> plain)."""
    ids, g, idx = rec[det]
    if len(g) < floor:
        return 0.0
    ww = np.asarray(w, float)[idx]
    den = np.sqrt(0.25 * (ww ** 2).sum())
    return float((ww * (g - 0.5)).sum() / den) if den > 0 else 0.0


def matrix(sset, attack, det, floor, zfun=None):
    """[problem][sample] z for an index set (e.g. 'kgw_d3.0'). Missing text (unparsable/empty) -> 0."""
    pairs, index = load()
    zfun = zfun or (lambda h, rec: z_plain(rec, det, floor))
    return np.array([[zfun(h, pairs[h]) if h else 0.0 for h in row] for row in index[sset][attack]])


def boot_idx(n=164, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, n, n) for _ in range(B)]


def auroc_ci(pos, neg, idxs):
    """pos: [problem] or [problem][k]; neg [problem]. Bootstrap over problems, pos samples pooled per resample."""
    pos = [np.atleast_1d(p) for p in pos]
    pt = C.auroc(np.concatenate(pos), neg)
    bs = [C.auroc(np.concatenate([pos[i] for i in ix]), neg[ix]) for ix in idxs]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return pt, lo, hi


def human_fpr(neg, thr=4.0):
    return float((np.asarray(neg) > thr).mean())
