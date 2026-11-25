"""Clean detection on the OpenCoder MBPP-test generations made on Colab: AUROC vs human canonical and vs base.

(Adapted from scripts/qwen_detect.py.)

Qwen has its own tokenizer and output vocabulary (stored in the K7 JSON), so KGW hashes over that vocabulary.
Completion text only, h=1, dedupe, z = 0 under the floor (20 and 5). Bootstrap CI over problems.
usage: python scripts/mbpp_detect.py > results/mbpp_detect.md
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from attack_report import auroc
from src import evalgen, kgw, norm
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
vocab = norm.NormVocab(tok)
rng = np.random.default_rng(0)
B = 1000


def detectors(V):
    def kg(text):
        r = kgw.detect_ids(tok.encode(text, add_special_tokens=False), V, h=1, dedupe=True)
        return r["z"], r["n"]

    def nm(variant):
        def f(text):
            r = norm.detect_norm(vocab, tok.encode(text, add_special_tokens=False), variant=variant)
            return (r["z"] if r["n"] else 0.0), r["n"]
        return f
    return {"kgw": kg, "norm:struct": nm("struct"), "norm:all": nm("all")}


def ci(pos, neg):
    d = []
    for _ in range(B):
        idx = rng.integers(0, len(pos), len(pos))
        d.append(auroc(np.concatenate([pos[i] for i in idx]), np.concatenate([neg[i] for i in idx])))
    return np.percentile(d, [2.5, 97.5])


print("# OpenCoder-1.5B-Instruct on MBPP-test: pass@1 and clean detection\n")
print("Colab generations, n=2, completion-only text, h=1 with dedupe. AUROC of the watermarked cell against human canonical "
      f"solutions and the base samples; z=0 under the floor. 95% CI over problems ({B} resamples, seed 0).\n")
d = {}
import glob
for f in sorted(glob.glob("results/raw/colab/mbpp_*.json")):
    d.update(json.load(open(f)))
local = json.load(open("results/raw/local/mbpp_local.json")) if os.path.exists("results/raw/local/mbpp_local.json") else {}
for c, v in local.items():  # generated on the Apple GPU (MPS); the device is part of the cell name
    d[c + "@mps"] = dict(v, vocab=d["base"]["vocab"])
V = d["base"]["vocab"]
probs, _ = evalgen.load_task("mbpp")
det = detectors(V)
print("| cell | pass@1 | syntax err % | detector | floor | AUROC vs human | AUROC vs base |\n| --- | --- | --- | --- | --- | --- | --- |")
cache = {}
for dn, f in det.items():
    cache[("human", dn)] = [[f(p["canonical"])] for p in probs]
    for cell in d:
        cache[(cell, dn)] = [[f(t) for t in ts] for ts in d[cell]["gens"]]
def delta(c):
    return float(c.split("_d")[1].split("@")[0])


order = [(c, "kgw") for c in sorted((c for c in d if c.startswith("kgw")), key=delta)]
order += [(c, dn) for c in sorted((c for c in d if c.startswith("knorm")), key=delta) for dn in ("norm:struct", "norm:all")]
for cell, dn in order:
    p1, se = d[cell]["summary"]["pass1"], d[cell]["summary"]["syntax_err"]
    for floor in (20, 5):
        def z(rows):
            return [np.array([zz if n >= floor else 0.0 for zz, n in r]) for r in rows]
        pos, hum, base = z(cache[(cell, dn)]), z(cache[("human", dn)]), z(cache[("base", dn)])
        lo, hi = ci(pos, hum)
        print(f"| {cell} | {p1:.1f} | {se:.1f} | {dn} | {floor} | {auroc(np.concatenate(pos), np.concatenate(hum)):.3f} "
              f"[{lo:.3f}, {hi:.3f}] | {auroc(np.concatenate(pos), np.concatenate(base)):.3f} |")
print(f"\nBase pass@1 {d['base']['summary']['pass1']:.1f}, syntax errors {d['base']['summary']['syntax_err']:.1f}%.")
