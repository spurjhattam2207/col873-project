"""Score the Llama paraphrase of the best-of-k selected programs (K2b), the held-out test for selection.

Rows keyed knormS3_robust, knormA3_robust, kgw3_robust, kgw2_robust (robust picks of K1 cells). Negatives are the
paraphrased human programs from the first paraphrase run (K2). Each key is scored by its own detector (norm struct,
norm all, KGW), floors 20 and 5, AUROC with a 95% bootstrap CI over problems. The unselected paraphrase AUROCs
(results/paraphrase_notes.md) are the comparison. Also reports the pass rate of the paraphrased programs.
usage: python scripts/paraphrase_eval_selected.py > results/paraphrase_selected.md
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import attack_eval as A
from attack_report import auroc
from src import evalgen
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
A.MIN_TOK = 0
DET = {"knormS3_robust": "norm:struct", "knormA3_robust": "norm:all", "kgw3_robust": "kgw", "kgw2_robust": "kgw"}
dets = {s: A.make_detector(s, tok) for s in set(DET.values())}
probs, _ = evalgen.load_task("humaneval")
byid = {p["id"]: p for p in probs}
sel = json.load(open("results/raw/k2b/k2b_paraphrase.json"))["rows"]
hum = [r for r in json.load(open("results/raw/k2/k2_paraphrase.json"))["rows"] if r["key"] == "human"]
rng = np.random.default_rng(0)
B = 1000


def one(r):
    p = byid[r["id"]]
    body = A.body_text(r["code"], p["entry"]) if r["code"] else None
    out = dict(key=r["key"], id=r["id"], passed=bool(r["code"]) and bool(A.run_tests("humaneval", p, r["code"])))
    for s, d in dets.items():
        out[s] = d(body) if body is not None else (0.0, 0)
    return out


with ThreadPoolExecutor(4) as ex:
    rs, rh = list(ex.map(one, sel)), list(ex.map(one, hum))
order = [p["id"] for p in probs]
print("# Paraphrase attack on best-of-k selected programs (held-out attack)\n")
print("Llama-3.1-8B-Instruct paraphrase of the robust picks (K1 cells, default key). AUROC vs paraphrased human code, "
      "95% CI by bootstrap over problems; floors on distinct scored pairs. The unselected programs scored 0.51 to 0.57 "
      "(`results/paraphrase_notes.md`).\n")
print("| selected cell | paraphrase pass rate | detector | floor | AUROC vs paraphrased human |\n| --- | --- | --- | --- | --- |")
for key, det in DET.items():
    mine = {r["id"]: r for r in rs if r["key"] == key}
    hh = {r["id"]: r for r in rh}
    ids = [i for i in order if i in mine and i in hh]
    if not ids:
        continue
    p1 = 100 * np.mean([mine[i]["passed"] for i in ids])
    for floor in (20, 5):
        pos = np.array([mine[i][det][0] if mine[i][det][1] >= floor else 0.0 for i in ids])
        neg = np.array([hh[i][det][0] if hh[i][det][1] >= floor else 0.0 for i in ids])
        bs = []
        for _ in range(B):
            idx = rng.integers(0, len(ids), len(ids))
            bs.append(auroc(pos[idx], neg[idx]))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"| {key} | {p1:.1f} | {det} | {floor} | {auroc(pos, neg):.3f} [{lo:.3f}, {hi:.3f}] |")
