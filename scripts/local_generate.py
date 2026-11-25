"""Local (Apple GPU or CPU) generation and scoring for OpenCoder-1.5B-Instruct cells, same harness as the Kaggle kernels.

usage: WM_DEVICE=mps python scripts/local_generate.py --task mbpp --cells base kgw_d2.0 knorm_d3.0 --n 2 --out results/raw/local_mbpp.json
Cells: base, kgw_d<delta>, knorm_d<delta>, knorm0_d<delta> (context-free class lists, h=0). One cell at a time is written to the output file as it finishes.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, ".")
os.environ.setdefault("WM_DEVICE", "mps")
from src import evalgen, kgw, norm

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="mbpp")
ap.add_argument("--cells", nargs="+", required=True)
ap.add_argument("--n", type=int, default=2)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--out", required=True)
a = ap.parse_args()
from transformers import AutoTokenizer, LogitsProcessorList

MODEL = "infly/OpenCoder-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
vocab = norm.NormVocab(tok)
probs, stop = evalgen.load_task(a.task, a.limit)
out = json.load(open(a.out)) if os.path.exists(a.out) else {}
for cell in a.cells:
    if cell in out:
        continue
    kind, _, d = cell.partition("_d")

    def mk(plen, kind=kind, d=d):
        from transformers import LogitsProcessorList as L
        if kind == "kgw":
            return L([kgw.KGWProcessor(evalgen.LAST_VOCAB, delta=float(d))])
        return L([norm.NormProcessor(vocab, plen, h=0 if kind == "knorm0" else 1, delta=float(d), struct_only=False)])
    mk.wants_plen = True
    t0 = time.time()
    gens, perf = evalgen.generate(MODEL, a.task, probs, stop, a.n, 0.2, 512, a.bs, make_processors=None if kind == "base" else mk)
    comps = [gens[i] for i in range(len(probs))]
    res, syn = evalgen.score(a.task, probs, comps)
    s = evalgen.summarize(res, syn)
    print(cell, json.dumps(s), round(time.time() - t0), "s", flush=True)
    out[cell] = dict(summary=s, gens=comps, passed=res, n=a.n, ids=[p["id"] for p in probs], perf=perf)
    json.dump(out, open(a.out, "w"))
