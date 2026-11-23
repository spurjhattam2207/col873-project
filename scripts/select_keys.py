"""Replicate the KGW vs KGW-norm comparison and best-of-k selection on other keys (K9: keys 102 and 103, n=10).

For each key and method: AUROC vs human (same key) on clean and combined-attack text, for the unselected pool and
for the robust pick among k = 3, 5, 10 candidates (averaged over 30 random subsets), plus pass@1 of the pick. Floor 5.
usage: python scripts/select_keys.py > results/select_keys.md
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import attack_eval as A
from attack_report import auroc
from src import evalgen, kgw, norm
from transformers import AutoTokenizer

FLOOR, V, REPS = 5, 96640, 30
rng = np.random.default_rng(0)
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
vocab = norm.NormVocab(tok)
probs, _ = evalgen.load_task("humaneval")
n_prob = len(probs)
cells = {}
for g in (0, 1):
    cells.update(json.load(open(f"results/raw/k9/k9_{g}.json")))
human = json.load(open("results/raw/attack_he_human.json"))


def det(kind, key):
    def f(body):
        ids = tok.encode(body, add_special_tokens=False)
        if kind == "kgw":
            r = kgw.detect_ids(ids, V, h=1, key=key, dedupe=True)
            z, n = r["z"], r["n"]
        else:
            r = norm.detect_norm(vocab, ids, h=1, key=key, variant=kind)
            z, n = (r["z"] if r["n"] else 0.0), r["n"]
        return z if n >= FLOOR else 0.0
    return f


def zmat(cell, f):
    out = np.zeros((n_prob, 10, 2))
    for i, p in enumerate(probs):
        for j, c in enumerate(cells[cell]["gens"][i][:10]):
            for a_i, atk in enumerate(("identity", "combo")):
                b = A.body_text(A.attack(atk, A.program("humaneval", p, c)), p["entry"])
                out[i, j, a_i] = f(b) if b is not None else 0.0
    return out


print("# Second and third key: KGW vs KGW-norm, with best-of-k selection (K9, HumanEval n=10, floor 5)\n")
print("AUROC vs human scored with the same key; clean and combined attack; k=1 is the unselected pool. Robust pick = highest "
      f"min(clean z, combo z) among k random samples of the 10 (mean of {REPS} subsets).\n")
print("| key | method | k | pass@1 | clean | combo |\n| --- | --- | --- | --- | --- | --- |")
for key in (102, 103):
    for name, kind, cell in (("KGW d3", "kgw", f"kgw_d3.0_key{key}"), ("KGW-norm struct d3", "struct", f"knorm_d3.0_key{key}"),
                             ("KGW-norm all d3", "all", f"knorm_d3.0_key{key}")):
        f = det(kind, key)
        S = zmat(cell, f)
        passed = np.array(cells[cell]["passed"], float)
        hz = {atk: np.array([f(row[0]["body"]) if row[0]["body"] else 0.0 for row in human["attacks"][atk]]) for atk in ("identity", "combo")}
        pool = (100 * passed.mean(), auroc(S[:, :, 0].ravel(), np.tile(hz["identity"], 10)) if False else
                auroc(S[:, :, 0].ravel(), hz["identity"]), auroc(S[:, :, 1].ravel(), hz["combo"]))
        print(f"| {key} | {name} | 1 (pool) | {pool[0]:.1f} | {pool[1]:.3f} | {pool[2]:.3f} |", flush=True)
        for k in (3, 5, 10):
            res = []
            for _ in range(REPS):
                sel = []
                for i in range(n_prob):
                    sub = rng.choice(10, k, replace=False)
                    sel.append(sub[int(np.argmax(np.minimum(S[i, sub, 0], S[i, sub, 1])))])
                ar = np.arange(n_prob)
                res.append((100 * passed[ar, sel].mean(), auroc(S[ar, sel, 0], hz["identity"]), auroc(S[ar, sel, 1], hz["combo"])))
            m = np.mean(res, 0)
            print(f"| {key} | {name} | {k} | {m[0]:.1f} | {m[1]:.3f} | {m[2]:.3f} |", flush=True)
