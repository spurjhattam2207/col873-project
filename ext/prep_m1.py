"""Build every attacked text needed for M1 (and reused by M2/M4): 10 samples x 164 problems per K1 cell, human solutions,
and the held-out paraphrase (prompt B) programs.
Writes results_ext/raw/texts.jsonl.gz (unique {h, prefix, body}) and results_ext/raw/index.json.gz ({set: {attack: [[h|None]]}}).
usage: python -m ext.prep_m1
"""
import gzip
import json
import time

from ext import common as C
from src import evalgen

probs = C.probs()
texts, index = {}, {}


def add(prefix_body):
    if prefix_body is None:
        return None
    h = C.h_of(*prefix_body)
    texts[h] = dict(h=h, prefix=prefix_body[0], body=prefix_body[1])
    return h


def attacked(prob, src, attacks):
    return {a: add(C.split_program(C.attack(a, src), prob["entry"])) for a in attacks}


t0 = time.time()
for cell in C.CELLS_K1:
    gens = C.k1_cell(cell)["gens"]
    index[cell] = {a: [] for a in C.ATTACKS}
    for p, comps in zip(probs, gens):
        rows = [attacked(p, evalgen.code_only("humaneval", p, c), C.ATTACKS) for c in comps]
        for a in C.ATTACKS:
            index[cell][a].append([r[a] for r in rows])
    print(cell, len(texts), round(time.time() - t0), "s", flush=True)
index["human"] = {a: [] for a in C.ATTACKS}
for p in probs:
    r = attacked(p, p["prompt"] + "\n" + p["canonical"], C.ATTACKS)
    for a in C.ATTACKS:
        index["human"][a].append([r[a]])
# paraphrase B (K2d): programs are already paraphrased, no further attack
byid = {p["id"]: p for p in probs}
rows = json.load(open("results/raw/k2d/k2d_paraphrase.json"))["rows"]
keys = sorted({r["key"] for r in rows})
for k in keys:
    index["paraB/" + k] = {"paraB": [[add(C.split_program(r["code"], byid[r["id"]]["entry"])) if r["code"] else None]
                                      for r in sorted((r for r in rows if r["key"] == k), key=lambda r: [p["id"] for p in probs].index(r["id"]))]}
C.write_gz("results_ext/raw/texts.jsonl.gz", texts.values())
with gzip.open("results_ext/raw/index.json.gz", "wt") as f:
    json.dump(index, f)
print(len(texts), "unique texts", round(time.time() - t0), "s")
