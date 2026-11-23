"""How detection and pass@1 scale with the number of candidates k in best-of-k selection.

For each problem the 10 K1 samples are subsampled to k (30 random subsets), the robust pick (highest
min(clean z, z after strip+rename+black)) is taken, and AUROC vs human and pass@1 are averaged over subsets.
Floor 5 on scored pairs for every method. z per sample is cached in results/raw/scaling_<cell>.json.
usage: python scripts/selection_scaling.py k1_knorm_d3.0:norm:struct k1_kgw_d3.0:kgw > results/selection_scaling.md
"""
import json
import os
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
KS = (1, 2, 3, 5, 7, 10)
REPS = 30
rng = np.random.default_rng(0)
probs, _ = evalgen.load_task("humaneval")
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
n_prob = len(probs)


def z(det, comp, prob, atk):
    b = A.body_text(A.attack(atk, A.program("humaneval", prob, comp)), prob["entry"])
    if b is None:
        return 0.0
    zz, n = det(b)
    return zz if n >= FLOOR else 0.0


human = json.load(open("results/raw/attack_he_human.json"))
print("# Selection scaling: AUROC and pass@1 against k (HumanEval, OpenCoder-1.5B-Instruct)\n")
print(f"Robust pick among k random samples of the 10 per problem, averaged over {REPS} random subsets; floor {FLOOR}; "
      "AUROC vs human on clean and combined-attack text. k=1 is an unselected single sample.\n")
print("| cell | k | pass@1 | AUROC clean | AUROC combo |\n| --- | --- | --- | --- | --- |")
rows = []
for spec in sys.argv[1:]:
    cell, det_spec = spec.split(":", 1)
    det = A.make_detector(det_spec, tok)
    name = cell.replace("k1_", "", 1)
    for g in (0, 1):
        d = json.load(open(f"results/raw/k1/k1_{g}.json"))
        if name in d:
            comps, passed = d[name]["gens"], np.array(d[name]["passed"], float)
    cache = f"results/raw/scaling_{name}_{det_spec.replace(':', '-')}.json"
    if os.path.exists(cache):
        S = np.array(json.load(open(cache)))
    else:
        S = np.array([[[z(det, c, probs[i], a) for a in ("identity", "combo")] for c in comps[i]] for i in range(n_prob)])
        json.dump(S.tolist(), open(cache, "w"))
    hz = {a: np.array([(lambda zn: zn[0] if zn[1] >= FLOOR else 0.0)(det(row[0]["body"])) if row[0]["body"] else 0.0
                       for row in human["attacks"][a]]) for a in ("identity", "combo")}
    for k in KS:
        out = []
        for _ in range(REPS):
            sel = []
            for i in range(n_prob):
                sub = rng.choice(S.shape[1], k, replace=False)
                sel.append(sub[int(np.argmax(np.minimum(S[i, sub, 0], S[i, sub, 1])))])
            out.append((passed[np.arange(n_prob), sel].mean() * 100,
                        auroc(S[np.arange(n_prob), sel, 0], hz["identity"]),
                        auroc(S[np.arange(n_prob), sel, 1], hz["combo"])))
        m = np.mean(out, 0)
        rows.append((cell, det_spec, k, *m))
        print(f"| {cell} ({det_spec}) | {k} | {m[0]:.1f} | {m[1]:.3f} | {m[2]:.3f} |", flush=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for cell, det_spec in sorted({(r[0], r[1]) for r in rows}):
    r = [x for x in rows if x[0] == cell and x[1] == det_spec]
    ax[0].plot([x[2] for x in r], [x[5] for x in r], marker="o", label=f"{cell.replace('k1_', '')} ({det_spec})")
    ax[1].plot([x[2] for x in r], [x[3] for x in r], marker="o")
ax[0].set_ylabel("AUROC combo"); ax[1].set_ylabel("pass@1")
for a_ in ax:
    a_.set_xlabel("candidates k")
ax[0].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig("results/fig_selection_scaling.png", dpi=160)
