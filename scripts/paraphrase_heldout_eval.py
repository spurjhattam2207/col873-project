"""Score the held-out paraphrase (prompt B, temperature 0.7) of first, robust5 and para5 picks (K2d).

AUROC vs human solutions paraphrased with the same prompt B, floors 5 and 20, 95% CI by bootstrap over problems, and
paired differences para5 - first and para5 - robust5 (same problems, same resamples). This is the test of whether
paraphrase-aware selection generalises to a paraphrase it never saw.
usage: python scripts/paraphrase_heldout_eval.py > results/paraphrase_heldout.md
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
DET = {"knorm": "norm:struct", "kgw": "kgw"}
dets = {s: A.make_detector(s, tok) for s in set(DET.values())}
probs, _ = evalgen.load_task("humaneval")
byid = {p["id"]: p for p in probs}
order = [p["id"] for p in probs]
rows = json.load(open("results/raw/k2d/k2d_paraphrase.json"))["rows"]


def one(r):
    p = byid[r["id"]]
    body = A.body_text(r["code"], p["entry"]) if r["code"] else None
    out = dict(key=r["key"], id=r["id"], passed=bool(r["code"]) and bool(A.run_tests("humaneval", p, r["code"])))
    for s, d in dets.items():
        out[s] = d(body) if body is not None else (0.0, 0)
    return out


with ThreadPoolExecutor(4) as ex:
    res = list(ex.map(one, rows))
by = {}
for r in res:
    by.setdefault(r["key"], {})[r["id"]] = r
rng = np.random.default_rng(0)
B = 1000
idxs = [rng.integers(0, len(order), len(order)) for _ in range(B)]


def vec(key, det, floor):
    return np.array([by[key][i][det][0] if by[key][i][det][1] >= floor else 0.0 for i in order])


print("# Held-out paraphrase test of paraphrase-aware selection (prompt B, temperature 0.7)\n")
print("Selection used paraphrase prompt A at temperature 0.2; these programs are paraphrased with a different prompt and "
      "temperature. AUROC vs human solutions paraphrased the same way; 95% CI by bootstrap over problems (1000 resamples, seed 0). "
      "`first` is unselected, `robust5` selects on clean and combined-attack z, `para5` also on the prompt-A paraphrase z.\n")
print("| cell | selection | paraphrase pass rate | floor | AUROC vs paraphrased human |\n| --- | --- | --- | --- | --- |")
for tag, det in DET.items():
    for mode in ("first", "robust5", "para5"):
        key = f"{tag}_{mode}"
        p1 = 100 * np.mean([by[key][i]["passed"] for i in order])
        for floor in (5, 20):
            pos, neg = vec(key, det, floor), vec("human", det, floor)
            bs = [auroc(pos[ix], neg[ix]) for ix in idxs]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            print(f"| {tag} ({det}) | {mode} | {p1:.1f} | {floor} | {auroc(pos, neg):.3f} [{lo:.3f}, {hi:.3f}] |")
print("\n## Paired differences (para5 minus baseline), same problems\n")
print("| cell | baseline | floor | difference in AUROC |\n| --- | --- | --- | --- |")
for tag, det in DET.items():
    for base in ("first", "robust5"):
        for floor in (5, 20):
            neg = vec("human", det, floor)
            a, b = vec(f"{tag}_para5", det, floor), vec(f"{tag}_{base}", det, floor)
            d = [auroc(a[ix], neg[ix]) - auroc(b[ix], neg[ix]) for ix in idxs]
            lo, hi = np.percentile(d, [2.5, 97.5])
            print(f"| {tag} | {base} | {floor} | {auroc(a, neg) - auroc(b, neg):+.3f} [{lo:+.3f}, {hi:+.3f}] |")
