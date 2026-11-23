"""Recompute the best-of-k picks (clean and robust) for chosen K1 cells, scoring only clean and combined attack.

Same rule as select_best_of_k.py (floor 5, robust = argmax of min(clean z, combo z)); writes
results/raw/picks_<cell>_<detector>.json, which scripts/make_k2_inputs.py can read.
usage: python scripts/make_picks.py k1_knorm_d3.0:norm:struct k1_kgw_d3.0:kgw ...
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import attack_eval as A
from src import evalgen
from transformers import AutoTokenizer

FLOOR = 5
A.MIN_TOK = 0
probs, _ = evalgen.load_task("humaneval")
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)


def z(det, comp, prob, atk):
    b = A.body_text(A.attack(atk, A.program("humaneval", prob, comp)), prob["entry"])
    if b is None:
        return 0.0
    zz, n = det(b)
    return zz if n >= FLOOR else 0.0


for spec in sys.argv[1:]:
    cell, det_spec = spec.split(":", 1)
    det = A.make_detector(det_spec, tok)
    name = cell.replace("k1_", "", 1)
    for g in (0, 1):
        d = json.load(open(f"results/raw/k1/k1_{g}.json"))
        if name in d:
            comps = d[name]["gens"]
    clean = [[z(det, c, probs[i], "identity") for c in comps[i]] for i in range(len(probs))]
    combo = [[z(det, c, probs[i], "combo") for c in comps[i]] for i in range(len(probs))]
    picks = {"clean": [int(np.argmax(c)) for c in clean],
             "robust": [int(np.argmax([min(a, b) for a, b in zip(clean[i], combo[i])])) for i in range(len(probs))]}
    json.dump(dict(cell=cell, detector=det_spec, floor=FLOOR, picks=picks),
              open(f"results/raw/picks_{cell}_{det_spec.replace(':', '-')}.json", "w"))
    print("picks written for", spec, flush=True)
