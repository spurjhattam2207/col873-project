"""Pick demo files for `python -m src.detect`: a watermarked function, the same function after the combined
attack (strip, rename, black), and the human solution to the same problem.

Uses the robust best-of-10 pick of K1 KGW-norm d3 (structural scoring, default floor 20). The files are modules of the first 15 problems whose picked sample passes the tests (fixed rule, no
selection on z), so the demo shows how evidence accumulates over a file.
usage: python scripts/make_demo.py   (writes demo/watermarked.py, demo/attacked.py, demo/human.py)
"""
import json
import os
import sys

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import attack_eval as A
from src import detect, evalgen
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(detect.TOKENIZER, trust_remote_code=True)
probs, _ = evalgen.load_task("humaneval")
picks = json.load(open("results/raw/picks_k1_knorm_d3.0_norm-struct.json"))["picks"]["robust"]
gens = json.load(open("results/raw/k1/k1_0.json"))["knorm_d3.0"]
# fixed rule, no cherry-picking: the first N problems whose picked sample passes the tests
N = 15
wm, att, hu = [], [], []
for i, p in enumerate(probs):
    if len(wm) == N:
        break
    if not gens["passed"][i][picks[i]]:
        continue
    prog = A.program("humaneval", p, gens["gens"][i][picks[i]])
    wm.append(prog)
    att.append(A.attack("combo", prog))
    hu.append(p["prompt"] + "\n" + p["canonical"])
os.makedirs("demo", exist_ok=True)
for name, parts in (("watermarked", wm), ("attacked", att), ("human", hu)):
    text = "\n\n".join(x.rstrip("\n") for x in parts) + "\n"
    open(f"demo/{name}.py", "w").write(text)
    z, n = detect.score(text, "kgw-norm", 15485863, "struct", tok, whole=True)
    print(f"{name}: {len(parts)} functions, scored pairs {n}, z = {z:.2f}")
