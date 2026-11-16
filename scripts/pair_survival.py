"""Share of scored pairs in the clean text that are still scored after each attack.

Plain KGW scores (previous LM token, token); the norm detector scores (lexical context, token class).
Texts are the attacked entry-function bodies saved by attack_eval.py. Pairs are pooled over samples
(a pair counts for the sample it occurs in).
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from transformers import AutoTokenizer
from src import norm

A = ["black", "ruff", "strip", "rename", "combo"]
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
V = norm.NormVocab(tok)
enc = lambda t: tok.encode(t, add_special_tokens=False)
kgw_pairs = lambda ids: set(zip(ids[:-1], ids[1:]))
rows = ["| source | detector | " + " | ".join(A) + " |", "| --- | --- | " + " | ".join("---" for _ in A) + " |"]
for src in ("human", "base", "kgw_2.0"):
    d = json.load(open(f"results/raw/attack_he_{src}.json"))["attacks"]
    for name, fn in (("KGW (prev token)", lambda b: kgw_pairs(enc(b))),
                     ("norm h=1 struct", lambda b: set(norm.scored_pairs(V, enc(b), 1, "struct"))),
                     ("norm h=1 all", lambda b: set(norm.scored_pairs(V, enc(b), 1, "all")))):
        cells = []
        for a in A:
            kept = tot = 0
            for r0, ra in zip(d["identity"], d[a]):
                for x, y in zip(r0, ra):
                    if x["body"] is None or y["body"] is None:
                        continue
                    p0 = fn(x["body"])
                    kept, tot = kept + len(p0 & fn(y["body"])), tot + len(p0)
            cells.append(f"{kept / tot:.3f}")
        rows.append(f"| {src} | {name} | " + " | ".join(cells) + " |")
        print(rows[-1], flush=True)
open("results/pair_survival.md", "w").write("# Pair survival, HumanEval (15-16 Nov)\n\nShare of clean scored pairs still scored after the attack.\n"
                                           "Completion-only (entry body), distinct pairs, pooled over parsed samples.\n\n" + "\n".join(rows) + "\n")
