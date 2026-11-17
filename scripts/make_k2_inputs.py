"""Programs for the Llama paraphrase attack: one sample per problem for human, base and chosen K1 cells.

The unit is the whole program (prompt plus completion), as in attack_eval. Writes kaggle/k2_paraphrase/inputs.json.
usage: python scripts/make_k2_inputs.py kgw_d2.0 kgw_d3.0 knorm_d3.0 ...
"""
import json
import sys

sys.path.insert(0, ".")
from src import evalgen

probs, _ = evalgen.load_task("humaneval")
cells = {}
for g in (0, 1):
    cells.update(json.load(open(f"results/raw/k1/k1_{g}.json")))
rows = []
for p in probs:
    rows.append(dict(key="human", id=p["id"], program=p["prompt"] + "\n" + p["canonical"]))
for name in ["base"] + sys.argv[1:]:
    d = cells[name]
    assert d["ids"] == [p["id"] for p in probs]
    for p, g in zip(probs, d["gens"]):
        rows.append(dict(key=name, id=p["id"], program=evalgen.code_only("humaneval", p, g[0])))
json.dump(dict(prompt=open("configs/paraphrase_prompt.txt").read(), rows=rows), open("kaggle/k2_paraphrase/inputs.json", "w"))
print(len(rows), "programs")
