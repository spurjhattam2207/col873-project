"""Score the K2 paraphrases: pass rate of the paraphrased program, then detection (floors applied afterwards).

Negatives are the paraphrased human programs, scored by each method's own detector.
usage: python scripts/paraphrase_eval.py --out results/raw/paraphrase_scores.json
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import attack_eval as A
from attack_report import auroc
from src import evalgen

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
A.MIN_TOK = 0  # floors are applied below, so the raw z and n are kept
dets = {s: A.make_detector(s, tok) for s in ("kgw", "norm:struct", "norm:all")}
probs, _ = evalgen.load_task("humaneval")
byid = {p["id"]: p for p in probs}
rows = json.load(open("results/raw/k2/k2_paraphrase.json"))["rows"]


def one(r):
    p = byid[r["id"]]
    body = A.body_text(r["code"], p["entry"]) if r["code"] else None
    out = dict(key=r["key"], id=r["id"], parsed=body is not None,
               passed=bool(r["code"]) and bool(A.run_tests("humaneval", p, r["code"])))
    for s, d in dets.items():
        out[s] = d(body) if body is not None else (0.0, 0)
    return out


with ThreadPoolExecutor(4) as ex:
    res = list(ex.map(one, rows))
json.dump(res, open(a.out, "w"))

keys = sorted({r["key"] for r in res})
by = {k: [r for r in res if r["key"] == k] for k in keys}
print("pass rate of paraphrase:", {k: round(float(np.mean([r["passed"] for r in by[k]])), 3) for k in keys})
use = {"kgw_d2.0": "kgw", "kgw_d3.0": "kgw", "knorm_d3.0": "norm:struct", "knorm_d3.0 (all)": "norm:all"}
for name, det in use.items():
    k = name.split(" ")[0]
    for floor in (20, 5):
        for subset in ("all", "functional"):
            def z(rs):
                return np.array([x[det][0] if x[det][1] >= floor else 0.0 for x in rs if subset == "all" or x["passed"]])
            neg = z(by["human"])
            print(f"{name:18s} floor {floor:2d} {subset:10s} AUROC vs paraphrased human "
                  f"{auroc(z(by[k]), neg):.3f}  (n pos {len(z(by[k]))}, neg {len(neg)})")
