"""Local (Apple GPU) log-probs for K1 cells that results/raw/logprobs_*.json does not cover. usage: python -m ext.lp_local knorm_d3.0"""
import json
import sys

from ext import common as C, fwd

cell = sys.argv[1]
items = [dict(key=cell, id=p["id"], j=j, prompt=p["prompt"], comp=c) for p, g in zip(C.probs(), C.k1_cell(cell)["gens"]) for j, c in enumerate(g)]
fwd.m4(items, f"results_ext/raw/lp_{cell}.jsonl", dev="mps", bs=8)
print("done", len(items))
