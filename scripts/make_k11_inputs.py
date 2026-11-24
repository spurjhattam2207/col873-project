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
items = []
for cell in ("sweet_t0.9_d2.0", "sweet_t0.9_d3.0", "sweet_t0.6_d3.0"):
    d = json.load(open(f"results/raw/attack_he_k1_{cell}.json"))
    for atk in ATK:
        for i, row in enumerate(d["attacks"][atk]):
            for j, x in enumerate(row):
                if x["body"]:
                    items.append(dict(key=f"{cell}|{atk}|{i}|{j}", prompt=probs[i]["prompt"], body=x["body"]))
d = json.load(open("results/raw/attack_he_human.json"))
for atk in ATK:
    for i, row in enumerate(d["attacks"][atk]):
        if row[0]["body"]:
            items.append(dict(key=f"human|{atk}|{i}|0", prompt=probs[i]["prompt"], body=row[0]["body"]))
json.dump(items, open("kaggle/k11_sweet/inputs.json", "w"))
print(len(items), "bodies")
