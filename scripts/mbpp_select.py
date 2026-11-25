"""Best-of-k selection on MBPP-test (a second benchmark): does the operating-point shift seen on HumanEval repeat?

Six samples per problem (Apple GPU) for KGW at delta 1 and 2, robust pick (highest min of clean z and combined-attack z), floor 5,
mean over 30 random subsets; AUROC vs the human canonical solutions (attacked the same way). pass@1 of the pick from the cell.
usage: python scripts/mbpp_select.py > results/mbpp_select.md
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import attack_eval as A
from attack_report import auroc
from src import evalgen
from transformers import AutoTokenizer

FLOOR, REPS, KS = 5, 30, (1, 3, 5, 6)
A.MIN_TOK = 0
rng = np.random.default_rng(0)
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
probs, _ = evalgen.load_task("mbpp")
n_prob = len(probs)
det = A.make_detector("kgw", tok)
cells = {}
for f in ("results/raw/local/mbpp_n6.json", "results/raw/local/mbpp_n6_d2.json"):
    try:
        cells.update(json.load(open(f)))
    except FileNotFoundError:
        pass


def z(code):
    if not code:
        return 0.0
    b = A.body_text(code, None)
    if b is None:
        return 0.0
    zz, n = det(b)
    return zz if n >= FLOOR else 0.0


hz = {"identity": np.array([z(p["canonical"]) for p in probs]),
      "combo": np.array([z(A.attack("combo", p["canonical"])) for p in probs])}
print("# Best-of-k on MBPP-test (OpenCoder-1.5B-Instruct, KGW, floor 5, six samples per problem, Apple GPU)\n")
print("Robust pick among k random samples (mean of 30 subsets); AUROC vs the human canonical solutions on clean and "
      "combined-attack text; k=1 is an unselected sample.\n")
print("| cell | k | pass@1 | clean | combo |\n| --- | --- | --- | --- | --- |")
for name, g in cells.items():
    passed = np.array(g["passed"], float)
    S = np.array([[[z(c), z(A.attack("combo", c))] for c in g["gens"][i]] for i in range(n_prob)])
    ar = np.arange(n_prob)
    for k in KS:
        res = []
        for _ in range(REPS):
            sel = []
            for i in range(n_prob):
                sub = rng.choice(S.shape[1], k, replace=False)
                sel.append(sub[int(np.argmax(np.minimum(S[i, sub, 0], S[i, sub, 1])))])
            res.append((100 * passed[ar, sel].mean(), auroc(S[ar, sel, 0], hz["identity"]), auroc(S[ar, sel, 1], hz["combo"])))
        m = np.mean(res, 0)
        print(f"| {name} | {k} | {m[0]:.1f} | {m[1]:.3f} | {m[2]:.3f} |", flush=True)
