"""SWEET detection on the K1 SWEET cells, clean and under attack, from the entropies computed by K11.

SWEET scores only positions whose next-token entropy is at least tau, so its detector needs the language model (a forward
pass over prompt + body). z over distinct (previous token, token) pairs among the kept positions; z = 0 under the floor.
AUROC vs human code, first two samples per problem, bootstrap CI over problems. usage: python scripts/sweet_eval.py > results/sweet_eval.md
"""
import json
import math
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from attack_report import auroc
from src import kgw

V, B = 96640, 1000
ATK = ("identity", "black", "ruff", "strip", "rename", "combo")
rng = np.random.default_rng(0)
ent = json.load(open("results/raw/k11/k11_sweet.json"))
keymap = json.load(open("results/raw/k11_keymap.json"))
k1 = {}
for g in (0, 1):
    k1.update(json.load(open(f"results/raw/k1/k1_{g}.json")))
CELLS = {"sweet_t0.9_d2.0": 0.9, "sweet_t0.9_d3.0": 0.9, "sweet_t0.6_d3.0": 0.6}


def z(key, tau, floor):
    r = ent.get(str(keymap[key])) if key in keymap else None
    if r is None:
        return 0.0
    ids, e = r["ids"], r["ent"]
    seen, g, n = set(), 0, 0
    for i in range(1, len(ids)):
        if e[i] < tau:
            continue
        pair = (ids[i - 1], ids[i])
        if pair in seen:
            continue
        seen.add(pair)
        g += kgw.count_green([ids[i - 1], ids[i]], V, 0.5, 1, 15485863)[0]
        n += 1
    return (g - n / 2) / math.sqrt(n / 4) if n >= floor else 0.0


print("# SWEET detection (HumanEval, OpenCoder-1.5B-Instruct, default key)\n")
print("The detector keeps only positions with entropy at least tau and needs the language model at detection, unlike KGW-norm. "
      "AUROC vs human code on clean and attacked text; floors 20 and 5 on distinct scored pairs; 95% CI over problems for the clean value.\n")
print("| cell | pass@1 | floor | clean | black | ruff | strip | rename | combo |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for cell, tau in CELLS.items():
    p1 = k1[cell]["summary"]["pass1"]
    for floor in (20, 5):
        out = []
        for atk in ATK:
            pos = [[z(f"{cell}|{atk}|{i}|{j}", tau, floor) for j in range(2)] for i in range(164)]
            neg = [z(f"human|{atk}|{i}|0", tau, floor) for i in range(164)]
            a = auroc(np.concatenate([np.array(r) for r in pos]), np.array(neg))
            if atk == "identity":
                bs = []
                for _ in range(B):
                    idx = rng.integers(0, 164, 164)
                    bs.append(auroc(np.concatenate([np.array(pos[i]) for i in idx]), np.array([neg[i] for i in idx])))
                lo, hi = np.percentile(bs, [2.5, 97.5])
                out.append(f"{a:.3f} [{lo:.3f}, {hi:.3f}]")
            else:
                out.append(f"{a:.3f}")
        print(f"| {cell} | {p1:.1f} | {floor} | " + " | ".join(out) + " |", flush=True)
