"""Programs for the Llama paraphrase attack on the best-of-k selected samples (the held-out attack for the selection).

Reads results/raw/picks_*.json (scripts/make_picks.py) and the K1 generations; writes kaggle/k2b_selected/inputs.json.
usage: python scripts/make_k2b_inputs.py robust k1_knorm_d3.0:norm-struct:knormS3 k1_kgw_d3.0:kgw:kgw3 ...
       (mode, then cell:detector-with-dashes:key)
"""
import json
import sys

sys.path.insert(0, ".")
from src import evalgen

probs, _ = evalgen.load_task("humaneval")
mode, rows = sys.argv[1], []
for spec in sys.argv[2:]:
    cell, det, key = spec.split(":")[0], ":".join(spec.split(":")[1:-1]), spec.split(":")[-1]
    picks = json.load(open(f"results/raw/picks_{cell}_{det}.json"))["picks"][mode]
    gens = None
    for g in (0, 1):
        d = json.load(open(f"results/raw/k1/k1_{g}.json"))
        if cell.replace("k1_", "", 1) in d:
            gens = d[cell.replace("k1_", "", 1)]["gens"]
    for p, c, k in zip(probs, gens, picks):
        rows.append(dict(key=f"{key}_{mode}", id=p["id"], program=evalgen.code_only("humaneval", p, c[k])))
json.dump(dict(prompt=open("configs/paraphrase_prompt.txt").read(), rows=rows), open("kaggle/k2b_selected/inputs.json", "w"))
print(len(rows), "programs")
