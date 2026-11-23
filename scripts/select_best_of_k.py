"""Best-of-k selection by watermark strength, with and without simulating the attacks at generation time.

The K1 cells have 10 samples per problem. For each problem we pick one sample:
  none   : every sample (the unselected average, what the earlier tables report)
  clean  : the sample with the highest clean z
  robust : the sample with the highest min(clean z, z after the combined attack strip+rename+black)
Selection never looks at the tests, so pass@1 should stay near the unselected value; we measure it.
The defender is assumed to simulate the combined attack when selecting. Black, ruff, strip and rename are the
parts of that attack (or close to it), so they are not independent held-out attacks; the Llama paraphrase attack is.

Scoring: entry-function body, h=1, dedupe, z = 0 under the floor (5 here, stated in the output).
usage: python scripts/select_best_of_k.py <cell:detector> ...   e.g.  k1_knorm_d3.0:norm:all  k1_kgw_d3.0:kgw
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import attack_eval as A
from attack_report import auroc
from src import evalgen

import os
FLOOR = int(os.environ.get("FLOOR", 5))
A.MIN_TOK = 0  # raw z and n are kept; the floor is applied below
ATK = A.ATTACKS
B = 1000
rng = np.random.default_rng(0)
probs, _ = evalgen.load_task("humaneval")
n_prob = len(probs)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)


def zf(zn):
    return zn[0] if zn[1] >= FLOOR else 0.0


def sample_scores(comp, prob, det):
    """z per attack for one completion."""
    src = A.program("humaneval", prob, comp)
    out = {}
    for a in ATK:
        b = A.body_text(A.attack(a, src), prob["entry"])
        out[a] = zf(det(b)) if b is not None else 0.0
    return out


def cell_gens(cell):
    for g in (0, 1):
        d = json.load(open(f"results/raw/k1/k1_{g}.json"))
        if cell in d:
            return d[cell]
    raise KeyError(cell)


human = json.load(open("results/raw/attack_he_human.json"))
lines = ["# Best-of-k selection by watermark strength (HumanEval, OpenCoder-1.5B-Instruct)\n",
         f"10 samples per problem from the K1 cell; floor {FLOOR} on scored pairs for every method; AUROC vs human, "
         f"95% CI by bootstrap over problems ({B} resamples, seed 0). `none` is the unselected pool. `clean` picks the highest "
         "clean z, `robust` picks the highest min(clean z, z after strip+rename+black). Selection never uses the tests. "
         "Cost: k = 10 generations per delivered sample.\n",
         "| cell | selection | pass@1 | AUROC identity | black | ruff | strip | rename | combo |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
for spec in sys.argv[1:]:
    cell, det_spec = spec.split(":", 1)
    det = A.make_detector(det_spec, tok)
    g = cell_gens(cell.replace("k1_", "", 1))
    comps = g["gens"]
    hz = {a: [zf(det(row[0]["body"])) if row[0]["body"] else 0.0 for row in human["attacks"][a]] for a in ATK}
    S = [[sample_scores(c, probs[i], det) for c in comps[i]] for i in range(n_prob)]  # [problem][sample][attack]
    passed = g["passed"]
    pick = {"none": None,
            "clean": [int(np.argmax([s["identity"] for s in S[i]])) for i in range(n_prob)],
            "robust": [int(np.argmax([min(s["identity"], s["combo"]) for s in S[i]])) for i in range(n_prob)]}
    json.dump(dict(cell=cell, detector=det_spec, floor=FLOOR, picks={m: v for m, v in pick.items() if v is not None}),
              open(f"results/raw/picks{FLOOR}_{cell}_{det_spec.replace(':', '-')}.json", "w"))
    for mode, sel in pick.items():
        pos = {a: [np.array([s[a] for s in S[i]]) if sel is None else np.array([S[i][sel[i]][a]]) for i in range(n_prob)]
               for a in ATK}
        p1 = 100 * np.mean([x for r in passed for x in r]) if sel is None else 100 * np.mean([passed[i][sel[i]] for i in range(n_prob)])
        cells = []
        for a in ATK:
            pt = auroc(np.concatenate(pos[a]), np.array(hz[a]))
            bs = []
            for _ in range(B):
                idx = rng.integers(0, n_prob, n_prob)
                bs.append(auroc(np.concatenate([pos[a][i] for i in idx]), np.array([hz[a][i] for i in idx])))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            cells.append(f"{pt:.3f} [{lo:.3f}, {hi:.3f}]")
        lines.append(f"| {cell} ({det_spec}) | {mode} | {p1:.1f} | " + " | ".join(cells) + " |")
        print(lines[-1], flush=True)
open(f"results/best_of_k_floor{FLOOR}.md", "w").write("\n".join(lines) + "\n")
