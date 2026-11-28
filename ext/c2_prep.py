"""C2: apply the held-out mechanical attacks to every K1 sample (10 per problem) and the human solutions, run the tests on the
attacked program, and score pairs. Writes results_ext/raw/c2_{texts,index,pairs}. usage: python -m ext.c2_prep
"""
import gzip
import json
import pickle
import time
from concurrent.futures import ThreadPoolExecutor

from ext import attacks2 as A2, common as C, pairs as P
import attack_eval as AE  # noqa: E402  (scripts/ is put on sys.path by ext.common)
from src import evalgen

probs = C.probs()
texts, index, meta = {}, {}, {}


def run(args):
    cell, i, j, src = args
    out = {}
    for name, fn in A2.ATTACKS2.items():
        kw = dict(seed=7000 + i * 10 + j) if name in ("rename_w", "unused") else {}
        s2 = fn(src, **kw)
        sp = C.split_program(s2, probs[i]["entry"])
        out[name] = dict(applied=s2 != src, sp=sp, passed=(AE.run_tests("humaneval", probs[i], s2) if s2 != src else None))
    return cell, i, j, out


jobs = []
for cell in C.CELLS_K1:
    for i, (p, comps) in enumerate(zip(probs, C.k1_cell(cell)["gens"])):
        for j, c in enumerate(comps):
            jobs.append((cell, i, j, evalgen.code_only("humaneval", p, c)))
for i, p in enumerate(probs):
    jobs.append(("human", i, 0, p["prompt"] + "\n" + p["canonical"]))
t0 = time.time()
with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(run, jobs))
print("attacked + tested", round(time.time() - t0), "s", flush=True)
for cell, i, j, out in res:
    for a, r in out.items():
        key = (cell, a)
        index.setdefault(key, {})[(i, j)] = None
        if r["sp"] is not None:
            h = C.h_of(*r["sp"])
            texts[h] = dict(h=h, prefix=r["sp"][0], body=r["sp"][1])
            index[key][(i, j)] = h
        meta.setdefault(key, {})[(i, j)] = (r["applied"], r["passed"])
idx_out = {f"{c}|{a}": [[index[(c, a)][(i, j)] for j in range(10 if c != "human" else 1)] for i in range(164)] for (c, a) in index}
meta_out = {f"{c}|{a}": [[list(meta[(c, a)][(i, j)]) for j in range(10 if c != "human" else 1)] for i in range(164)] for (c, a) in meta}
json.dump(dict(index=idx_out, meta=meta_out), gzip.open("results_ext/raw/c2_index.json.gz", "wt"))
C.write_gz("results_ext/raw/c2_texts.jsonl.gz", texts.values())
pr = P.build(list(texts.values()))
pickle.dump(pr, gzip.open("results_ext/raw/c2_pairs.pkl.gz", "wb"))
print(len(texts), "texts", round(time.time() - t0), "s")
