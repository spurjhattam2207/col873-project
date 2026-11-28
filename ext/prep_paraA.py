"""Pairs for the prompt-A paraphrases (K2, K2b, K2c) for M2. Writes results_ext/raw/paraA_{index,pairs}.
index[key] = [per problem: [h or None per sample]]. usage: python -m ext.prep_paraA"""
import gzip
import json
import pickle

from ext import common as C, pairs as P

probs = C.probs()
order = {p["id"]: i for i, p in enumerate(probs)}
texts, index = {}, {}
for f in ("k2/k2_paraphrase", "k2b/k2b_paraphrase", "k2c/k2c_paraphrase"):
    for r in json.load(open(f"results/raw/{f}.json"))["rows"]:
        i = order[r["id"]]
        sp = C.split_program(r["code"], probs[i]["entry"]) if r["code"] else None
        h = None
        if sp:
            h = C.h_of(*sp)
            texts[h] = dict(h=h, prefix=sp[0], body=sp[1])
        index.setdefault(r["key"], [[None] for _ in probs])[i] = [h]
json.dump(index, gzip.open("results_ext/raw/paraA_index.json.gz", "wt"))
pickle.dump(P.build(list(texts.values())), gzip.open("results_ext/raw/paraA_pairs.pkl.gz", "wb"))
print(len(index), "keys", len(texts), "texts")
