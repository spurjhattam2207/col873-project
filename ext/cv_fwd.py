"""Forward pass for the model-aware (control-variate) KGW detector.

Per text and body token k >= 1: the unbiased generator's top-K next-token ids and probabilities, without the prompt
(BOS + body) and with it (prefix + body). The green mass G_k under any key is then sum(top-K probs of green ids)
+ gamma * (1 - top-K mass). Texts: KGW d1/d2/d3 and human (identity, combo) from texts.jsonl.gz, plus the unwatermarked
OpenCoder samples ('base' K1 cell), built the same way as ext.prep_m1.
Writes results_ext/raw/cv_topk.npz (git-ignored) and results_ext/raw/cv_base_index.json.gz, cv_base_texts.jsonl.gz.
usage: python -m ext.cv_fwd [bs]
"""
import gzip
import json
import os
import sys
import time

import numpy as np
import torch

from ext import common as C, fwd
from src import evalgen

K = 64
OUT = "results_ext/raw/cv_topk.npz"
dev = "mps"


def base_texts():
    probs = C.probs()
    texts, index = {}, {a: [] for a in ("identity", "combo")}
    for p, comps in zip(probs, C.k1_cell("base")["gens"]):
        rows = {a: [] for a in index}
        for c in comps:
            src = evalgen.code_only("humaneval", p, c)
            for a in index:
                sp = C.split_program(C.attack(a, src), p["entry"])
                h = C.h_of(*sp) if sp else None
                if sp:
                    texts[h] = dict(h=h, prefix=sp[0], body=sp[1])
                rows[a].append(h)
        for a in index:
            index[a].append(rows[a])
    return texts, index


def main(bs=8):
    _, index = __import__("ext.core", fromlist=["load"]).load()
    allt = {r["h"]: r for r in C.read_gz("results_ext/raw/texts.jsonl.gz")}
    need = set()
    for c in ("kgw_d1.0", "kgw_d2.0", "kgw_d3.0", "human"):
        for a in ("identity", "combo"):
            need.update(h for row in index[c][a] for h in row if h)
    if not os.path.exists("results_ext/raw/cv_base_index.json.gz"):
        bt, bi = base_texts()
        C.write_gz("results_ext/raw/cv_base_texts.jsonl.gz", bt.values())
        json.dump(bi, gzip.open("results_ext/raw/cv_base_index.json.gz", "wt"))
    for r in C.read_gz("results_ext/raw/cv_base_texts.jsonl.gz"):
        allt[r["h"]] = r
        need.add(r["h"])
    todo = [allt[h] for h in sorted(need)]
    print("texts", len(todo), flush=True)
    tok, m = fwd.load(fwd.GEN, dev)
    out = {}
    t0 = time.time()
    for n, chunk in enumerate(fwd.batches(todo, lambda t: len(t["body"]), bs)):
        ids = [tok.encode(t["body"], add_special_tokens=False)[:fwd.MAXB] for t in chunk]
        prs = [tok(t["prefix"], add_special_tokens=True)["input_ids"][-400:] for t in chunk]
        for tag, seqs, start in (("np", [[tok.bos_token_id] + i for i in ids], [0] * len(ids)),
                                 ("p", [p + i for p, i in zip(prs, ids)], [len(p) - 1 for p in prs])):
            lg = fwd.run_forward(m, seqs, dev)
            for t, i, s, l in zip(chunk, ids, start, lg):
                p = torch.softmax(l[s:s + len(i)].float(), -1)
                v, ix = p.topk(K, -1)
                out[(t["h"], tag)] = (ix.cpu().numpy().astype(np.int32), v.cpu().numpy().astype(np.float16), np.array(i, np.int32))
        if n % 25 == 0:
            print(n * bs, len(todo), round(time.time() - t0), "s", flush=True)
    keys = sorted(out)
    np.savez_compressed(OUT, keys=np.array([f"{h}|{t}" for h, t in keys]),
                        ix=np.array([out[k][0] for k in keys], dtype=object), pv=np.array([out[k][1] for k in keys], dtype=object),
                        ids=np.array([out[k][2] for k in keys], dtype=object))
    print("saved", len(keys), round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
