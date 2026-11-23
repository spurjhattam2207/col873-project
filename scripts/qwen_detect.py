"""Clean detection on the K7 Qwen2.5-Coder generations (HumanEval, MBPP): AUROC vs human canonical and vs base.

Qwen has its own tokenizer and output vocabulary (stored in the K7 JSON), so KGW hashes over that vocabulary.
Completion text only, h=1, dedupe, z = 0 under the floor (20 and 5). Bootstrap CI over problems.
usage: K7DIR=k7b python scripts/qwen_detect.py > results/qwen_base_detect.md   (K7DIR=k7 for the Instruct run)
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

DIR = os.environ.get("K7DIR", "k7")  # k7 = Instruct, k7b = base
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B" + ("-Instruct" if DIR == "k7" else ""), trust_remote_code=True)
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


print(f"# Qwen2.5-Coder-1.5B{'-Instruct' if DIR == 'k7' else ''}: clean detection\n")
print("Raw-prompt harness (no chat template), n=5 (HumanEval) and n=2 (MBPP, base run), completion-only text, h=1 with dedupe. AUROC of the watermarked "
      f"cell against human canonical solutions and against the base samples; z=0 under the floor. 95% CI over problems ({B} resamples, seed 0).\n")
for task in ("humaneval", "mbpp"):
    d = json.load(open(f"results/raw/{DIR}/{DIR}_{task}.json"))
    V = d["base"]["vocab"]
    probs, _ = evalgen.load_task(task)
    det = detectors(V)
    print(f"## {task}\n\n| cell | pass@1 | detector | floor | AUROC vs human | AUROC vs base |\n| --- | --- | --- | --- | --- | --- |")
    cache = {}
    for dn, f in det.items():
        cache[("human", dn)] = [[f(p["canonical"])] for p in probs]
        for cell in d:
            cache[(cell, dn)] = [[f(t) for t in ts] for ts in d[cell]["gens"]]
    for cell, dn in (("kgw_d2", "kgw"), ("kgw_d3", "kgw"), ("knorm_d3", "norm:struct"), ("knorm_d3", "norm:all")):
        p1 = d[cell]["summary"]["pass1"]
        for floor in (20, 5):
            def z(rows):
                return [np.array([zz if n >= floor else 0.0 for zz, n in r]) for r in rows]
            pos, hum, base = z(cache[(cell, dn)]), z(cache[("human", dn)]), z(cache[("base", dn)])
            lo, hi = ci(pos, hum)
            print(f"| {cell} | {p1:.1f} | {dn} | {floor} | {auroc(np.concatenate(pos), np.concatenate(hum)):.3f} "
                  f"[{lo:.3f}, {hi:.3f}] | {auroc(np.concatenate(pos), np.concatenate(base)):.3f} |")
    print(f"\nBase pass@1 {d['base']['summary']['pass1']:.1f}, syntax errors {d['base']['summary']['syntax_err']:.1f}%.\n")
