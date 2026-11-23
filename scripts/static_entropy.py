"""Model-free entropy gate at detection: drop (context, class) pairs that a code corpus says are nearly forced.

SWEET scores only high-entropy positions but needs the language model to find them. Here the entropy of the
next class given the lexical context is read from counts over a held-out corpus (MBPP-train solutions), so the
gate needs no model and, because units are normalised, survives formatting and renaming. Generation is unchanged
(the K1 KGW-norm cells bias every class); only the detector changes. KGW gets the same treatment on
(previous token -> token) so the comparison is fair.

Threshold tau (nats) is chosen on problems 0-81 and reported on 82-163.
usage: python scripts/static_entropy.py [G] > results/static_entropy_g<G>.md   (G = gate context length, default 3)
"""
import collections
import json
import math
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from attack_report import auroc
from src import evalgen, kgw, norm
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
vocab = norm.NormVocab(tok)
V = 96640
R = "results/raw/attack_he_"
ATK = ("identity", "black", "ruff", "strip", "rename", "combo")
TAUS = (0.0, 0.5, 1.0, 1.5)
G = int(sys.argv[1]) if len(sys.argv) > 1 else 3  # context length of the gate table (the seed context stays h=1)
MIN_COUNT = 3  # contexts seen fewer times than this stay eligible (unknown is not forced)


def body_ids(code):
    return tok.encode(code, add_special_tokens=False)


def build_tables():
    probs, _ = evalgen.load_task("mbpp_train")
    tn, tk = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    for p in probs:
        ids = body_ids(p["canonical"])
        text, offs = vocab.pieces(ids)
        units = norm.lex_units(text)
        for i, (t, s) in enumerate(zip(ids, offs)):
            if i >= G:
                tk[tuple(ids[i - G:i])][t] += 1
            cid = int(vocab.cid[t])
            if cid == 0 or not norm.eligible(units, s, s + len(vocab.dec[t]), "all"):
                continue
            ctx = norm.context_at(units, s, G, closed=bool(vocab.lead_ws[t]))
            if len(ctx) == G:
                tn[ctx][cid] += 1
    return tn, tk


def entropy(c):
    n = sum(c.values())
    return n, -sum(v / n * math.log(v / n) for v in c.values())


def keep_fn(table, tau):
    memo = {}

    def keep(ctx):
        if ctx not in memo:
            n, h = entropy(table[ctx]) if ctx in table else (0, 0.0)
            memo[ctx] = n < MIN_COUNT or h >= tau
        return memo[ctx]
    return keep


def z_norm(body, tau, tn):
    ids = body_ids(body)
    text, offs = vocab.pieces(ids)
    units = norm.lex_units(text)
    k = keep_fn(tn, tau)
    seen, g, n = set(), 0, 0
    for t, s0 in zip(ids, offs):
        cid = int(vocab.cid[t])
        if cid == 0 or not norm.eligible(units, s0, s0 + len(vocab.dec[t]), "all"):
            continue
        closed = bool(vocab.lead_ws[t])
        c1 = norm.context_at(units, s0, 1, closed=closed)
        cg = norm.context_at(units, s0, G, closed=closed)
        if len(c1) < 1 or (c1, cid) in seen:
            continue
        seen.add((c1, cid))
        if len(cg) == G and not k(cg):
            continue
        g += norm.class_u(norm.ctx_seed(15485863, c1), cid) < 0.5
        n += 1
    return ((g - n / 2) / math.sqrt(n / 4) if n else 0.0), n


def z_kgw(body, tau, tk):
    ids = body_ids(body)
    k = keep_fn(tk, tau)
    seen, g, n = set(), 0, 0
    for i in range(max(1, G), len(ids)):
        key = (ids[i - 1], ids[i])
        if key in seen or not k(tuple(ids[i - G:i])):
            continue
        seen.add(key)
        g += kgw.count_green([ids[i - 1], ids[i]], V, 0.5, 1, 15485863)[0]
        n += 1
    return ((g - n / 2) / math.sqrt(n / 4) if n else 0.0), n


def scores(path, atk, fn):
    d = json.load(open(path))
    return [[fn(x["body"]) if x["body"] else (0.0, 0) for x in row] for row in d["attacks"][atk]]


def au(pos, neg, floor, idx):
    f = lambda rows: np.concatenate([np.array([z if n >= floor else 0.0 for z, n in rows[i]]) for i in idx])
    return auroc(f(pos), f(neg))


tn, tk = build_tables()
n_prob = 164
dev, test = list(range(0, 82)), list(range(82, 164))
cells = {"KGW d3": ("k1_kgw_d3.0", "kgw"), "KGW d2": ("k1_kgw_d2.0", "kgw"),
         "KGW-norm d3": ("k1_knorm_d3.0", "norm"), "KGW-norm d4": ("k1_knorm_d4.0", "norm")}
res = {}
for name, (src, kind) in cells.items():
    for tau in TAUS:
        fn = (lambda b, t=tau: z_kgw(b, t, tk)) if kind == "kgw" else (lambda b, t=tau: z_norm(b, t, tn))
        for atk in ("identity", "combo"):
            pos = scores(f"{R}{src}.json", atk, fn)
            neg = scores(f"{R}human.json", atk, fn)
            for floor in (20, 5):
                res[(name, tau, atk, floor)] = (au(pos, neg, floor, dev), au(pos, neg, floor, test))

print(f"# Model-free entropy gate at detection, gate context length {G} (HumanEval, attacked text)\n")
print("The gate drops pairs whose next-class entropy given the last G units (G tokens for KGW), counted over MBPP-train solutions, is below tau "
      f"(contexts seen under {MIN_COUNT} times stay in). Same K1 generations, only the detector changes. "
      "Columns are AUROC vs human on problems 0-81 (dev, where tau is chosen) and 82-163 (test, reported). "
      "tau = 0 is the ungated detector.\n")
for floor in (20, 5):
    print(f"## Floor {floor}\n\n| method | tau | clean dev | clean test | combo dev | combo test |\n| --- | --- | --- | --- | --- | --- |")
    for name in cells:
        for tau in TAUS:
            a, b, c, d = res[(name, tau, "identity", floor)] + res[(name, tau, "combo", floor)]
            print(f"| {name} | {tau} | {a:.3f} | {b:.3f} | {c:.3f} | {d:.3f} |")
    print()
