"""KGW-norm with context-free class lists (h=0): clean and combined-attack AUROC vs human, human FPR, floors 20 and 5.

Cells from results/raw/local/he_knorm0.json (HumanEval, OpenCoder-1.5B-Instruct, 5 samples per problem). Detector `norm:all:0`.
usage: python scripts/h0_eval.py > results/h0_eval.md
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

A.MIN_TOK = 0
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
det = A.make_detector("norm:all:0", tok)
probs, _ = evalgen.load_task("humaneval")
cells = json.load(open("results/raw/local/he_knorm0.json"))
human = json.load(open("results/raw/attack_he_human.json"))
hz = {a: [det(r[0]["body"]) if r[0]["body"] else (0.0, 0) for r in human["attacks"][a]] for a in ("identity", "combo")}
print("# KGW-norm with context-free class lists (h=0), HumanEval, OpenCoder-1.5B-Instruct\n")
print("| cell | pass@1 | floor | clean | combo | human FPR (z>4) |\n| --- | --- | --- | --- | --- | --- |")
for name, g in cells.items():
    z = {a: [] for a in ("identity", "combo")}
    for i, p in enumerate(probs):
        for c in g["gens"][i]:
            prog = A.program("humaneval", p, c)
            for a in z:
                b = A.body_text(A.attack(a, prog) if a == "combo" else prog, p["entry"])
                z[a].append(det(b) if b else (0.0, 0))
    for fl in (20, 5):
        f = lambda v: np.array([x if n >= fl else 0.0 for x, n in v])
        print(f"| {name} | {g['summary']['pass1']:.1f} | {fl} | {auroc(f(z['identity']), f(hz['identity'])):.3f} | "
              f"{auroc(f(z['combo']), f(hz['combo'])):.3f} | {(f(hz['identity']) > 4).mean():.3f} |", flush=True)
