"""Held-out paraphrase test for paraphrase-aware selection: a different prompt (B) and temperature 0.7.

Picks come from scripts/paraphrase_loop_picks.py (results/raw/loop_picks_<cell>.json). Rows: first, robust5 and para5
programs for KGW-norm d3 and KGW d3, plus the human solutions as negatives, all paraphrased with prompt B.
usage: python scripts/make_k2d_inputs.py
"""
import json
import sys

sys.path.insert(0, ".")
from src import evalgen

probs, _ = evalgen.load_task("humaneval")
rows = [dict(key="human", id=p["id"], program=p["prompt"] + "\n" + p["canonical"]) for p in probs]
for cell, tag in (("knorm_d3.0", "knorm"), ("kgw_d3.0", "kgw")):
    picks = json.load(open(f"results/raw/loop_picks_{cell}.json"))
    for g in (0, 1):
        d = json.load(open(f"results/raw/k1/k1_{g}.json"))
        if cell in d:
            gens = d[cell]["gens"]
    for mode, sel in picks.items():
        for p, c, j in zip(probs, gens, sel):
            rows.append(dict(key=f"{tag}_{mode}", id=p["id"], program=evalgen.code_only("humaneval", p, c[j])))
json.dump(dict(prompt=open("configs/paraphrase_prompt_b.txt").read(), rows=rows), open("kaggle/k2d_heldout/inputs.json", "w"))
print(len(rows), "programs")
