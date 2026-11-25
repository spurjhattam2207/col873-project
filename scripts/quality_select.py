"""Quality-aware best-of-k: filter candidates by the language model's own log-probability, then pick the strongest watermark.

Strategies among k random samples of the 10 per problem (mean of 30 subsets, floor 5, KGW, HumanEval, default key):
  robust       : highest min(clean z, combined-attack z)            (the earlier rule)
  quality+z    : keep the more likely half of the k candidates (mean token log-prob), then the robust pick among them
  logprob only : highest mean token log-prob (no watermark signal), to show what the proxy alone does to pass@1
z per sample is cached in results/raw/qs_<cell>.json. usage: python scripts/quality_select.py > results/quality_select.md
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import attack_eval as A
from attack_report import auroc
from src import evalgen
from transformers import AutoTokenizer

FLOOR, REPS, KS = 5, 30, (5, 10)
CELLS = ("kgw_d1.0", "kgw_d2.0", "kgw_d3.0")
A.MIN_TOK = 0
rng = np.random.default_rng(0)
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
det = A.make_detector("kgw", tok)
probs, _ = evalgen.load_task("humaneval")
n_prob = len(probs)
human = json.load(open("results/raw/attack_he_human.json"))
k1 = {}
for g in (0, 1):
    k1.update(json.load(open(f"results/raw/k1/k1_{g}.json")))


def zf(body):
    if body is None:
        return 0.0
    zz, n = det(body)
    return zz if n >= FLOOR else 0.0


hz = {a: np.array([zf(row[0]["body"]) for row in human["attacks"][a]]) for a in ("identity", "combo")}
print("# Quality-aware best-of-k (HumanEval, OpenCoder-1.5B-Instruct, KGW, floor 5)\n")
print("Among k random samples per problem (mean of 30 subsets): `robust` picks the highest min(clean z, combined-attack z); "
      "`quality+z` first keeps the more likely half of the candidates by the model's mean token log-probability and then picks "
      "the robust best; `logprob only` picks the most likely sample. AUROC vs human on clean and combined-attack text.\n")
print("| cell | k | strategy | pass@1 | clean | combo |\n| --- | --- | --- | --- | --- | --- |")
for cell in CELLS:
    lp = np.array(json.load(open(f"results/raw/logprobs_{cell}.json")))
    passed = np.array(k1[cell]["passed"], float)
    cache = f"results/raw/qs_{cell}.json"
    if os.path.exists(cache):
        S = np.array(json.load(open(cache)))
    else:
        S = np.zeros((n_prob, 10, 2))
        for i, p in enumerate(probs):
            for j, c in enumerate(k1[cell]["gens"][i][:10]):
                prog = A.program("humaneval", p, c)
                S[i, j, 0] = zf(A.body_text(prog, p["entry"]))
                S[i, j, 1] = zf(A.body_text(A.attack("combo", prog), p["entry"]))
        json.dump(S.tolist(), open(cache, "w"))
    ar = np.arange(n_prob)
    for k in KS:
        acc = {s: [] for s in ("robust", "quality+z", "logprob only")}
        for _ in range(REPS):
            sel = {s: [] for s in acc}
            for i in range(n_prob):
                sub = rng.choice(10, k, replace=False)
                r = np.minimum(S[i, sub, 0], S[i, sub, 1])
                sel["robust"].append(sub[int(np.argmax(r))])
                keep = np.argsort(-lp[i, sub])[: (k + 1) // 2]
                sel["quality+z"].append(sub[keep[int(np.argmax(r[keep]))]])
                sel["logprob only"].append(sub[int(np.argmax(lp[i, sub]))])
            for s, v in sel.items():
                acc[s].append((100 * passed[ar, v].mean(), auroc(S[ar, v, 0], hz["identity"]), auroc(S[ar, v, 1], hz["combo"])))
        for s, v in acc.items():
            m = np.mean(v, 0)
            print(f"| {cell} | {k} | {s} | {m[0]:.1f} | {m[1]:.3f} | {m[2]:.3f} |", flush=True)
