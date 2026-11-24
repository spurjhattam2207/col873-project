"""Survival-filtered detector: score only token classes that tend to survive a paraphrase.

Selection of classes (train): problems 0-81, paraphrase prompt A (K2c), samples of the KGW-norm d3 cell. For each class
(token text with whitespace stripped) with at least MIN_N original pairs, the share of those pairs that also occur in the
paraphrase body. The detector keeps classes whose survival is at least tau.
Test: problems 82-163, a different paraphrase prompt and temperature (K2d, picks `first`), KGW-norm d3 programs vs human
solutions paraphrased the same way. AUROC at floors 5 and 20 against the unfiltered detectors (all classes, structural only).
usage: python scripts/survival_detector.py > results/survival_detector.md
"""
import collections
import json
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import attack_eval as A
from attack_report import auroc
from src import evalgen, norm
from transformers import AutoTokenizer

MIN_N, KEY, B = 30, 15485863, 1000
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
vocab = norm.NormVocab(tok)
probs, _ = evalgen.load_task("humaneval")
rng = np.random.default_rng(0)


def pairs(body, variant="all"):
    return norm.scored_pairs(vocab, tok.encode(body, add_special_tokens=False), 1, variant, True) if body else []


# train: class survival under paraphrase A
k1 = {}
for g in (0, 1):
    k1.update(json.load(open(f"results/raw/k1/k1_{g}.json")))
comps = k1["knorm_d3.0"]["gens"]
para = {(r["key"], r["id"]): r["code"] for r in json.load(open("results/raw/k2c/k2c_paraphrase.json"))["rows"]}
n_cls, s_cls = collections.Counter(), collections.Counter()
for i in range(82):
    p = probs[i]
    for j in range(5):
        b0 = A.body_text(A.program("humaneval", p, comps[i][j]), p["entry"])
        code = para.get((f"knorm_d3.0_{j}", p["id"]))
        b1 = A.body_text(code, p["entry"]) if code else None
        if not b0 or not b1:
            continue
        p1 = set(pairs(b1))
        for pr in set(pairs(b0)):
            n_cls[pr[1]] += 1
            s_cls[pr[1]] += pr in p1
rate = {c: s_cls[c] / n for c, n in n_cls.items() if n >= MIN_N}
print("# Survival-filtered detector (selected on problems 0-81 with paraphrase A, tested on 82-163 with paraphrase B)\n")
print(f"{len(rate)} classes have at least {MIN_N} training pairs; their survival rate: "
      f"median {np.median(list(rate.values())):.2f}, share at or above 0.9: {np.mean([v >= 0.9 for v in rate.values()]):.2f}. "
      "A pair is a (previous lexical unit, token class); it survives if it also occurs in the paraphrased body.\n")


def z(body, keep, floor):
    ps = [p for p in pairs(body) if keep is None or p[1] in keep]
    n = len(ps)
    if n < floor:
        return 0.0
    g = sum(norm.class_u(norm.ctx_seed(KEY, c), cid) < 0.5 for c, cid in ps)
    return (g - n / 2) / (n / 4) ** 0.5


rows = {r["key"] + "|" + r["id"]: r for r in json.load(open("results/raw/k2d/k2d_paraphrase.json"))["rows"]}
ids = [probs[i]["id"] for i in range(82, 164)]


def body(key, pid):
    r = rows[f"{key}|{pid}"]
    return A.body_text(r["code"], next(p["entry"] for p in probs if p["id"] == pid)) if r["code"] else None


human = {pid: body("human", pid) for pid in ids}
wm = {pid: body("knorm_first", pid) for pid in ids}
print("| detector | classes kept | floor | AUROC vs paraphrased human (prompt B) |\n| --- | --- | --- | --- |")
variants = [("all classes (unfiltered)", None)] + [(f"survival >= {t}", {c for c, v in rate.items() if v >= t}) for t in (0.6, 0.7, 0.8, 0.9)]
for name, keep in variants:
    for floor in (5, 20):
        pos = np.array([z(wm[p], keep, floor) if wm[p] else 0.0 for p in ids])
        neg = np.array([z(human[p], keep, floor) if human[p] else 0.0 for p in ids])
        bs = []
        for _ in range(B):
            ix = rng.integers(0, len(ids), len(ids))
            bs.append(auroc(pos[ix], neg[ix]))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"| {name} | {'all' if keep is None else len(keep)} | {floor} | {auroc(pos, neg):.3f} [{lo:.3f}, {hi:.3f}] |", flush=True)
