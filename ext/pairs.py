"""Distinct scored pairs of every text in texts.jsonl.gz under the three detectors (kgw, norm:struct, norm:all).
Writes results_ext/raw/pairs.pkl.gz: {h: {det: (pair ids int32, green bool, token index int32)}} plus the token count.
usage: python -m ext.pairs
"""
import gzip
import pickle
import time

import numpy as np
from transformers import AutoTokenizer

from ext import common as C, ewd
from src import norm

DETS = ["kgw", "norm:struct", "norm:all"]


def build(texts):
    tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
    vocab = norm.NormVocab(tok)
    gid = {d: {} for d in DETS}
    out, t0 = {}, time.time()
    for n, t in enumerate(texts):
        ids = tok.encode(t["body"], add_special_tokens=False)
        rec = dict(ntok=len(ids))
        for d in DETS:
            pr = ewd.kgw_pairs(ids) if d == "kgw" else ewd.norm_pairs(vocab, ids, d.split(":")[1])
            rec[d] = (np.array([gid[d].setdefault(p[0], len(gid[d])) for p in pr], np.int32),
                      np.array([p[1] for p in pr], bool), np.array([p[2] for p in pr], np.int32))
        out[t["h"]] = rec
        if n % 3000 == 0:
            print(n, round(time.time() - t0), "s", flush=True)
    return out


if __name__ == "__main__":
    out = build(C.read_gz("results_ext/raw/texts.jsonl.gz"))
    with gzip.open("results_ext/raw/pairs.pkl.gz", "wb") as f:
        pickle.dump(out, f)
    print(len(out))
