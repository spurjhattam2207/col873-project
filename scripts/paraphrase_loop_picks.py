"""Paraphrase-aware best-of-5: choose among 5 samples by min(clean z, combined-attack z, paraphrase z).

The defender runs the paraphraser (prompt A) on every candidate at selection time. Three picks per cell:
  first    : sample 0 (unselected)
  robust5  : argmax min(clean, combo) over the 5 candidates (what the earlier tables use, k=5)
  para5    : argmax min(clean, combo, paraphrase-A) over the 5 candidates
Writes results/raw/loop_picks_<cell>.json and results/paraphrase_loop_picks.md (in-sample AUROC under prompt A, which is
NOT the test: the held-out test paraphrases the picks with a different prompt, see scripts/make_k2d_inputs.py).
Floor 5. usage: python scripts/paraphrase_loop_picks.py
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import attack_eval as A
from attack_report import auroc
from src import evalgen
from transformers import AutoTokenizer

FLOOR = 5
A.MIN_TOK = 0
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
probs, _ = evalgen.load_task("humaneval")
n_prob = len(probs)
para = {(r["key"], r["id"]): r["code"] for r in json.load(open("results/raw/k2c/k2c_paraphrase.json"))["rows"]}
hpara = {r["id"]: r["code"] for r in json.load(open("results/raw/k2/k2_paraphrase.json"))["rows"] if r["key"] == "human"}
rng = np.random.default_rng(0)
B = 1000


def zf(det, body):
    if body is None:
        return 0.0
    z, n = det(body)
    return z if n >= FLOOR else 0.0


def zbody(det, code, p):
    return zf(det, A.body_text(code, p["entry"]) if code else None)


out = ["# Paraphrase-aware best-of-5 (in-sample under paraphrase prompt A; not the held-out test)\n",
       f"First 5 samples per problem, floor {FLOOR}. AUROC vs human paraphrased with the same prompt, 95% CI over problems. "
       "`first` is unselected, `robust5` selects on clean and combined-attack z, `para5` also on the paraphrase z. "
       "These numbers are in-sample for para5 (it selects on the same paraphrase); the held-out prompt-B test is separate.\n",
       "| cell | selection | pass@1 | clean | combo | paraphrase A |", "| --- | --- | --- | --- | --- | --- |"]
for cell, spec in (("knorm_d3.0", "norm:struct"), ("kgw_d3.0", "kgw")):
    det = A.make_detector(spec, tok)
    for g in (0, 1):
        d = json.load(open(f"results/raw/k1/k1_{g}.json"))
        if cell in d:
            comps, passed = d[cell]["gens"], np.array(d[cell]["passed"], float)[:, :5]
    S = np.zeros((n_prob, 5, 3))
    for i, p in enumerate(probs):
        for j in range(5):
            prog = A.program("humaneval", p, comps[i][j])
            S[i, j, 0] = zbody(det, prog, p) if False else zf(det, A.body_text(prog, p["entry"]))
            S[i, j, 1] = zf(det, A.body_text(A.attack("combo", prog), p["entry"]))
            S[i, j, 2] = zbody(det, para.get((f"{cell}_{j}", p["id"])), p)
    hz = {"clean": [], "combo": [], "para": []}
    for i, p in enumerate(probs):
        hprog = p["prompt"] + "\n" + p["canonical"]
        hz["clean"].append(zf(det, A.body_text(hprog, p["entry"])))
        hz["combo"].append(zf(det, A.body_text(A.attack("combo", hprog), p["entry"])))
        hz["para"].append(zbody(det, hpara.get(p["id"]), p))
    hz = {k: np.array(v) for k, v in hz.items()}
    ar = np.arange(n_prob)
    picks = {"first": np.zeros(n_prob, int),
             "robust5": np.argmax(np.minimum(S[:, :, 0], S[:, :, 1]), 1),
             "para5": np.argmax(np.minimum(np.minimum(S[:, :, 0], S[:, :, 1]), S[:, :, 2]), 1)}
    json.dump({m: v.tolist() for m, v in picks.items()}, open(f"results/raw/loop_picks_{cell}.json", "w"))
    for m, sel in picks.items():
        cols = []
        for c_i, key in enumerate(("clean", "combo", "para")):
            pos, neg = S[ar, sel, c_i], hz[key]
            bs = []
            for _ in range(B):
                idx = rng.integers(0, n_prob, n_prob)
                bs.append(auroc(pos[idx], neg[idx]))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            cols.append(f"{auroc(pos, neg):.3f} [{lo:.3f}, {hi:.3f}]")
        out.append(f"| {cell} ({spec}) | {m} | {100 * passed[ar, sel].mean():.1f} | " + " | ".join(cols) + " |")
        print(out[-1], flush=True)
open("results/paraphrase_loop_picks.md", "w").write("\n".join(out) + "\n")
