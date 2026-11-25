"""Best-of-k selection on a second model: Qwen2.5-Coder-1.5B (base), HumanEval, five samples per problem, KGW delta 2 and 3.

Same rule as for OpenCoder: robust pick (highest min of clean z and combined-attack z), floor 5, mean over 30 random subsets,
AUROC vs human solutions scored the same way. The Qwen tokenizer and its 151936-entry hash domain are used.
usage: python scripts/qwen_select.py > results/qwen_select.md
"""
import json
import os
import sys

import numpy as np

os.environ["TOKENIZER"] = "Qwen/Qwen2.5-Coder-1.5B"
os.environ["WM_VOCAB"] = "151936"
sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import attack_eval as A
from attack_report import auroc
from src import evalgen
from transformers import AutoTokenizer

FLOOR, REPS, KS = 5, 30, (1, 3, 5)
A.MIN_TOK = 0
rng = np.random.default_rng(0)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B", trust_remote_code=True)
det = A.make_detector("kgw", tok)
probs, _ = evalgen.load_task("humaneval")
n_prob = len(probs)
cells = json.load(open("results/raw/k7b/k7b_humaneval.json"))
human = json.load(open("results/raw/attack_he_human.json"))


def zf(body):
    if body is None:
        return 0.0
    zz, n = det(body)
    return zz if n >= FLOOR else 0.0


hz = {a: np.array([zf(row[0]["body"]) for row in human["attacks"][a]]) for a in ("identity", "combo")}
print("# Best-of-k on a second model (Qwen2.5-Coder-1.5B base, HumanEval, KGW, floor 5, five samples per problem)\n")
print("Robust pick among k random samples (mean of 30 subsets); AUROC vs human solutions on clean and combined-attack text; "
      "k=1 is an unselected sample.\n")
print("| cell | k | pass@1 | clean | combo |\n| --- | --- | --- | --- | --- |")
for name in ("kgw_d2", "kgw_d3"):
    g = cells[name]
    passed = np.array(g["passed"], float)
    S = np.zeros((n_prob, 5, 2))
    for i, p in enumerate(probs):
        for j in range(5):
            prog = A.program("humaneval", p, g["gens"][i][j])
            S[i, j, 0] = zf(A.body_text(prog, p["entry"]))
            S[i, j, 1] = zf(A.body_text(A.attack("combo", prog), p["entry"]))
    ar = np.arange(n_prob)
    for k in KS:
        res = []
        for _ in range(REPS):
            sel = []
            for i in range(n_prob):
                sub = rng.choice(5, k, replace=False)
                sel.append(sub[int(np.argmax(np.minimum(S[i, sub, 0], S[i, sub, 1])))])
            res.append((100 * passed[ar, sel].mean(), auroc(S[ar, sel, 0], hz["identity"]), auroc(S[ar, sel, 1], hz["combo"])))
        m = np.mean(res, 0)
        print(f"| {name} | {k} | {m[0]:.1f} | {m[1]:.3f} | {m[2]:.3f} |", flush=True)
