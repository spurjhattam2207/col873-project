"""Pairs for the four idea-A seeds (10 samples per problem): identity and combo texts. usage: python -m ext.prep_m4"""
import gzip
import json
import pickle

from ext import common as C, pairs as P
from src import evalgen

SRC = {"A_200": "k10/k10_0", "A_s2_200": "k10/k10_0", "A_s3_200": "k10b/rlgen_A_s3_200", "A_s4_200": "k10b/rlgen_A_s4_200"}
probs = C.probs()
texts, index = {}, {}
for cell, f in SRC.items():
    d = json.load(open(f"results/raw/{f}.json"))[cell]
    index[cell] = {a: [] for a in ("identity", "combo")}
    for p, comps in zip(probs, d["gens"]):
        rows = {a: [] for a in index[cell]}
        for c in comps:
            src = evalgen.code_only("humaneval", p, c)
            for a in rows:
                sp = C.split_program(C.attack(a, src), p["entry"])
                h = None
                if sp:
                    h = C.h_of(*sp)
                    texts[h] = dict(h=h, prefix=sp[0], body=sp[1])
                rows[a].append(h)
        for a in rows:
            index[cell][a].append(rows[a])
json.dump(index, gzip.open("results_ext/raw/m4_index.json.gz", "wt"))
pickle.dump(P.build(list(texts.values())), gzip.open("results_ext/raw/m4_pairs.pkl.gz", "wb"))
print(len(texts), "texts")
