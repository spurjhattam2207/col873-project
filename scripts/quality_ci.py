"""Paired bootstrap over problems for quality-aware selection at k=10 (deterministic picks) against the unselected pool.

For each KGW cell: difference in pass@1 and in AUROC (clean and combined attack, floor 5) between the quality+z pick and the
unselected samples (all ten per problem), 1000 resamples of problems, seed 0. Uses the cached z in results/raw/qs_<cell>.json.
usage: python scripts/quality_ci.py > results/quality_ci.md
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

FLOOR, B = 5, 1000
rng = np.random.default_rng(0)
A.MIN_TOK = 0
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
det = A.make_detector("kgw", tok)
probs, _ = evalgen.load_task("humaneval")
n = len(probs)
human = json.load(open("results/raw/attack_he_human.json"))


def zf(body):
    if body is None:
        return 0.0
    zz, m = det(body)
    return zz if m >= FLOOR else 0.0


hz = {a: np.array([zf(r[0]["body"]) for r in human["attacks"][a]]) for a in ("identity", "combo")}
k1 = {}
for g in (0, 1):
    k1.update(json.load(open(f"results/raw/k1/k1_{g}.json")))
idxs = [rng.integers(0, n, n) for _ in range(B)]
print("# Quality-aware selection at k=10 against the unselected samples: paired bootstrap\n")
print("Difference (quality+z minus unselected), KGW, HumanEval, floor 5, 95% CI over problems (1000 resamples).\n")
print("| cell | pass@1 difference | clean AUROC difference | combined AUROC difference |\n| --- | --- | --- | --- |")
for cell in ("kgw_d1.0", "kgw_d2.0", "kgw_d3.0"):
    S = np.array(json.load(open(f"results/raw/qs_{cell}.json")))
    lp = np.array(json.load(open(f"results/raw/logprobs_{cell}.json")))
    passed = np.array(k1[cell]["passed"], float)
    pick = np.array([np.argsort(-lp[i])[:5][int(np.argmax(np.minimum(S[i, np.argsort(-lp[i])[:5], 0], S[i, np.argsort(-lp[i])[:5], 1])))] for i in range(n)])
    ar = np.arange(n)
    sel = dict(p=passed[ar, pick], c=S[ar, pick, 0], k=S[ar, pick, 1])
    pool_p = passed.mean(1)
    out = []
    for name, key, hh in (("pass", "p", None), ("clean", "c", "identity"), ("combo", "k", "combo")):
        d = []
        for ix in idxs:
            if hh is None:
                d.append(100 * (sel["p"][ix].mean() - pool_p[ix].mean()))
            else:
                col = 0 if hh == "identity" else 1
                d.append(auroc(sel[key][ix], hz[hh][ix]) - auroc(S[ix, :, col].ravel(), np.repeat(hz[hh][ix], 10)))
        lo, hi = np.percentile(d, [2.5, 97.5])
        pt = (100 * (sel["p"].mean() - pool_p.mean())) if hh is None else (
            auroc(sel[key], hz[hh]) - auroc(S[:, :, 0 if hh == "identity" else 1].ravel(), np.repeat(hz[hh], 10)))
        out.append(f"{pt:+.3f} [{lo:+.3f}, {hi:+.3f}]" if hh else f"{pt:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    print(f"| {cell} | " + " | ".join(out) + " |", flush=True)
