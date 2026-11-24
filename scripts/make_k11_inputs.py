"""Inputs for the SWEET detection pass: attacked bodies of the K1 SWEET cells and of the human solutions.

SWEET's detector needs the language model's entropy at each scored token, so each body is sent to a kernel that runs one
forward pass over (problem prompt + body) and returns the entropies. Writes kaggle/k11_sweet/inputs.json.
usage: python scripts/make_k11_inputs.py
"""
import json
import sys

sys.path.insert(0, ".")
from src import evalgen

probs, _ = evalgen.load_task("humaneval")
ATK = ("identity", "black", "ruff", "strip", "rename", "combo")
uniq, ukeys, keymap = [], {}, {}  # each distinct (problem, body) is sent once; keymap sends every key to its entry
def add(key, i, body):
    k = (i, body)
    if k not in ukeys:
        ukeys[k] = len(uniq)
        uniq.append(dict(u=len(uniq), i=i, body=body))
    keymap[key] = ukeys[k]
for cell in ("sweet_t0.9_d2.0", "sweet_t0.9_d3.0", "sweet_t0.6_d3.0"):
    d = json.load(open(f"results/raw/attack_he_k1_{cell}.json"))
    for atk in ATK:
        for i, row in enumerate(d["attacks"][atk]):
            for j, x in enumerate(row):
                if x["body"]:
                    add(f"{cell}|{atk}|{i}|{j}", i, x["body"])
d = json.load(open("results/raw/attack_he_human.json"))
for atk in ATK:
    for i, row in enumerate(d["attacks"][atk]):
        if row[0]["body"]:
            add(f"human|{atk}|{i}|0", i, row[0]["body"])
json.dump(uniq, open("kaggle/k11_sweet/inputs.json", "w"))
json.dump(keymap, open("results/raw/k11_keymap.json", "w"))
print(len(uniq), "unique bodies for", len(keymap), "keys")
