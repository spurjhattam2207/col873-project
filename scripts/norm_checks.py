"""Gate G0 checks for src/norm.py: context agreement, human-code null over keys. CPU only.

Scoring convention: completion-only, first h units skipped, samples under 20 scored pairs get z = 0.
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from transformers import AutoTokenizer
from src import evalgen, norm

KEYS = [15485863, 1, 2, 3, 4]
MIN_N = 20
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
V = norm.NormVocab(tok)
enc = lambda t: tok.encode(t, add_special_tokens=False)

print("green draw, scalar vs vector:", max(abs(norm.class_u(norm.ctx_seed(7, ("for", "ID")), c) -
                                                  norm.class_u_vec(norm.ctx_seed(7, ("for", "ID")), 50)[c]) for c in range(50)))

for name, src in (("kgw delta 2 (HumanEval)", "kgw_2.0"), ("base (HumanEval)", "base")):
    d = json.load(open(f"results/raw/attack_he_{src}.json"))
    a = t = 0
    for row in d["comps"]:
        for c in row:
            x, y = norm.context_agreement(V, enc(c), h=1)
            a, t = a + x, t + y
    print(f"context agreement, {name}: {a}/{t} = {a / t:.4f}")

print("null over keys (human solutions)")
for task in ("humaneval", "mbpp"):
    probs, _ = evalgen.load_task(task)
    texts = [("\n" + p["canonical"]) if task == "humaneval" else p["canonical"] for p in probs]
    ids = [enc(t) for t in texts]
    for variant in ("struct", "all"):
        for h in (1, 2):
            per_key = []
            for k in KEYS:
                r = [norm.detect_norm(V, i, h=h, key=k, variant=variant) for i in ids]
                z = np.array([x["z"] if x["n"] >= MIN_N else 0.0 for x in r])
                per_key.append((z.mean(), z.std(), z.max(), np.mean([x["n"] < MIN_N for x in r])))
            pk = np.array(per_key)
            print(f"{task:9s} {variant:6s} h={h}: mean z per key {np.round(pk[:, 0], 2).tolist()} | sd {pk[:, 1].mean():.2f} | "
                  f"max z {pk[:, 2].max():.2f} | share under {MIN_N} pairs {pk[0, 3]:.2f}", flush=True)
