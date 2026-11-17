"""Mechanism check for the paraphrase attack: how many of a program's scored pairs survive the paraphrase.

For each method's programs, the distinct pairs of the original body that also occur in the paraphrase body,
as a fraction of the original's pairs (programs with at least 5 original pairs). Norm pairs are
(lexical context, class); KGW pairs are (previous token, token).
usage: python scripts/paraphrase_survival.py
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import attack_eval as A
from src import norm
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
v = norm.NormVocab(tok)
inp = {(r["key"], r["id"]): r["program"] for r in json.load(open("kaggle/k2_paraphrase/inputs.json"))["rows"]}
par = {(r["key"], r["id"]): r["code"] for r in json.load(open("results/raw/k2/k2_paraphrase.json"))["rows"]}


def enc(body):
    return tok.encode(body, add_special_tokens=False)


def kgw_pairs(body):
    ids = enc(body)
    return {(ids[i - 1], ids[i]) for i in range(1, len(ids))}


for key in ("human", "knorm_d3.0", "kgw_d3.0"):
    out = {"struct": [], "all": [], "kgw": []}
    for (k, i), prog in inp.items():
        if k != key or not par[(k, i)]:
            continue
        b0, b1 = A.body_text(prog), A.body_text(par[(k, i)])
        if b0 is None or b1 is None:
            continue
        for var in ("struct", "all"):
            p0 = set(norm.scored_pairs(v, enc(b0), 1, var, True))
            p1 = set(norm.scored_pairs(v, enc(b1), 1, var, True))
            if len(p0) >= 5:
                out[var].append(len(p0 & p1) / len(p0))
        q0, q1 = kgw_pairs(b0), kgw_pairs(b1)
        if len(q0) >= 5:
            out["kgw"].append(len(q0 & q1) / len(q0))
    print(key, {k: f"{np.mean(x):.3f} (n={len(x)})" for k, x in out.items()})
