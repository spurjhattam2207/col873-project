"""Key-permutation detector: count every scored occurrence (no dedupe) and calibrate the null with other keys.

Dedupe counts each (context, token) pair once, which keeps the z-test valid but throws away the repeats where a
watermark shows. Repeats break the independence the z-test needs, so instead the same text is re-scored under K random
keys; z_cal = (z_raw(key) - mean over keys) / std over keys. The null is calibrated on this exact text, so repetition,
length and structure are accounted for. Model-free, detection side only: the generations are the K1 cells unchanged.

Floor: a sample needs at least FLOOR scored occurrences (not distinct pairs) for a non-zero z_cal.
usage: python scripts/keyperm.py > results/keyperm.md
"""
import collections
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from attack_report import auroc
from src import norm
from transformers import AutoTokenizer

V = 96640
P = 2147483647
K = int(os.environ.get("KEYS", 50))
KEYS = [15485863] + [1000003 * (j + 1) + 17 for j in range(K)]  # key 0 is the real key
R = "results/raw/attack_he_"
ATK = ("identity", "black", "ruff", "strip", "rename", "combo")
B = 1000
rng = np.random.default_rng(0)
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
vocab = norm.NormVocab(tok)


def mix(x):
    x = (x * 1103515245 + 12345) % P
    x = (x * x + 0x9E3779B) % P
    return (x * 69069 + 1) % P


def kgw_green(prev, t, key):
    seed = (mix(key % P + prev + 1))
    return (mix(mix(t * 7919 + seed) + seed) % 100003) < 50001  # int(0.5 * 100003)


def occurrences(body, kind):
    """Counter over scored (context, class) occurrences, no dedupe."""
    ids = tok.encode(body, add_special_tokens=False)
    c = collections.Counter()
    if kind == "kgw":
        for i in range(1, len(ids)):
            c[(ids[i - 1], ids[i])] += 1
        return c
    text, offs = vocab.pieces(ids)
    units = norm.lex_units(text)
    for t, s in zip(ids, offs):
        cid = int(vocab.cid[t])
        if cid == 0 or not norm.eligible(units, s, s + len(vocab.dec[t]), "struct" if kind == "norm-struct" else "all"):
            continue
        ctx = norm.context_at(units, s, 1, closed=bool(vocab.lead_ws[t]))
        if len(ctx) == 1:
            c[(ctx, cid)] += 1
    return c


def zraw(counter, kind, key):
    n = sum(counter.values())
    if not n:
        return 0.0
    if kind == "kgw":
        g = sum(m for (a, b), m in counter.items() if kgw_green(a, b, key))
    else:
        g = sum(m for (ctx, cid), m in counter.items() if norm.class_u(norm.ctx_seed(key, ctx), cid) < 0.5)
    return (g - n / 2) / math.sqrt(n / 4)


def zcal(counter, kind, floor):
    n = sum(counter.values())
    if n < floor:
        return 0.0
    zs = [zraw(counter, kind, k) for k in KEYS]
    mu, sd = np.mean(zs[1:]), np.std(zs[1:])
    return (zs[0] - mu) / sd if sd > 0 else 0.0


def scores(path, atk, kind, floor):
    d = json.load(open(path))
    return [[zcal(occurrences(x["body"], kind), kind, floor) if x["body"] else 0.0 for x in row] for row in d["attacks"][atk]]


cells = {"KGW d3": ("k1_kgw_d3.0", "kgw"), "KGW-norm d3 struct": ("k1_knorm_d3.0", "norm-struct"),
         "KGW-norm d3 all": ("k1_knorm_d3.0", "norm-all"), "KGW-norm d4 struct": ("k1_knorm_d4.0", "norm-struct"),
         "KGW d2": ("k1_kgw_d2.0", "kgw")}
print("# Key-permutation detector (no dedupe, null calibrated by re-scoring under other keys)\n")
print(f"{K} extra keys per sample. Floor = minimum scored occurrences (not distinct pairs). AUROC vs human; 95% CI by bootstrap "
      f"over problems ({B} resamples, seed 0). Same K1 generations and the same attacked text as the deduped tables; "
      "only the detector changes.\n")
for floor in (20, 5):
    print(f"## Floor {floor} (scored occurrences)\n\n| method | " + " | ".join(ATK) + " |\n| --- | " + " | ".join("---" for _ in ATK) + " |")
    for name, (src, kind) in cells.items():
        out = []
        for atk in ATK:
            pos = scores(f"{R}{src}.json", atk, kind, floor)
            neg = scores(f"{R}human.json", atk, kind, floor)
            n = len(pos)
            pt = auroc(np.concatenate([np.array(r) for r in pos]), np.concatenate([np.array(r) for r in neg]))
            bs = []
            for _ in range(B):
                idx = rng.integers(0, n, n)
                bs.append(auroc(np.concatenate([np.array(pos[i]) for i in idx]), np.concatenate([np.array(neg[i]) for i in idx])))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            out.append(f"{pt:.3f} [{lo:.3f}, {hi:.3f}]")
        print(f"| {name} | " + " | ".join(out) + " |", flush=True)
    print()
