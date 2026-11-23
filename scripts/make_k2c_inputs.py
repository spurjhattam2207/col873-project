"""Programs for the paraphrase-in-the-loop selection: the first 5 samples per problem of two K1 cells.

Every sample is paraphrased with prompt A (the original prompt) so selection can score paraphrase survival;
the chosen programs are later paraphrased with a different prompt B as the held-out test.
usage: python scripts/make_k2c_inputs.py knorm_d3.0 kgw_d3.0
"""
import json
import sys

sys.path.insert(0, ".")
from src import evalgen

probs, _ = evalgen.load_task("humaneval")
rows = []
for cell in sys.argv[1:]:
    for g in (0, 1):
        d = json.load(open(f"results/raw/k1/k1_{g}.json"))
        if cell in d:
            gens = d[cell]["gens"]
    for j in range(5):
        for p, c in zip(probs, gens):
            rows.append(dict(key=f"{cell}_{j}", id=p["id"], program=evalgen.code_only("humaneval", p, c[j])))
json.dump(dict(prompt=open("configs/paraphrase_prompt.txt").read(), rows=rows), open("kaggle/k2c_loop/inputs.json", "w"))
print(len(rows), "programs")
