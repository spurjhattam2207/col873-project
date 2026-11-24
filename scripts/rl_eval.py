"""Evaluate the RL heads (K5): the head's own detector, human false positives, paired pass@1 tests, and head-free detection under attack.

Inputs: results/raw/k5/k5_{0,1}.json (HumanEval n=2 per head). Cells: ct (budget test), A, A_s2, C, sft (switch off).
Part 1: pass@1, AUROC of the head's own detector vs human code, false positive rate at z > 4 on human code, and for the
B-norm heads the paired difference in pass@1 against the SFT baseline (bootstrap over problems).
Part 2: the head-free norm detector (structural and all-class, floors 20 and 5) on clean and combo-attacked text.
usage: python scripts/rl_eval.py > results/rl_eval.md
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

tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
A.MIN_TOK = 0
probs, _ = evalgen.load_task("humaneval")
n_prob = len(probs)
rng = np.random.default_rng(0)
B = 1000
idxs = [rng.integers(0, n_prob, n_prob) for _ in range(B)]
cells = {}
for g in (0, 1):
    cells.update(json.load(open(f"results/raw/k5/k5_{g}.json")))
order = ["ct_100", "ct_200", "ct_300", "ct_400", "ct_500", "sft_0", "A_100", "A_200", "A_250", "A_s2_100", "A_s2_200", "A_s2_250",
         "C_100", "C_200", "C_250"]
order = [c for c in order if c in cells]
pass_pp = {c: np.array(cells[c]["passed"], float).mean(1) for c in cells}  # per problem
print("# RL heads: calibration, pass@1 and detection (HumanEval, OpenCoder-1.5B-Instruct, n=2 per problem)\n")
print("## Head's own detector\n")
print("Budget-test heads (ct) use the CodeTracer-style green rule; B-norm heads (A, A_s2, C, sft) use the head-gated B-norm "
      "detector. `sft` is the SFT head with the switch forced on (the baseline for the RL heads). FPR is the share of human "
      "solutions with z above 4. Paired difference in pass@1 is against `sft` over the same problems (95% bootstrap CI).\n")
print("| head | pass@1 | AUROC vs human | human FPR (z>4) | mean z samples | mean z human | pass@1 minus sft |\n| --- | --- | --- | --- | --- | --- | --- |")
for c in order:
    v = cells[c]
    zw, zh = np.array([x for r in v["z_wm"] for x in r]), np.array(v["z_human"])
    if c.startswith("ct") or c == "sft_0":
        diff = "-"
    else:
        d = [(pass_pp[c][ix] - pass_pp["sft_0"][ix]).mean() * 100 for ix in idxs]
        lo, hi = np.percentile(d, [2.5, 97.5])
        diff = f"{100 * (pass_pp[c] - pass_pp['sft_0']).mean():+.1f} [{lo:+.1f}, {hi:+.1f}]"
    print(f"| {c} | {v['summary']['pass1']:.1f} | {auroc(zw, zh):.3f} | {(zh > 4).mean():.3f} | {zw.mean():+.2f} | {zh.mean():+.2f} | {diff} |")

# part 2: head-free detection on attacked text
human = json.load(open("results/raw/attack_he_human.json"))
dets = {"struct": A.make_detector("norm:struct", tok), "all": A.make_detector("norm:all", tok)}


def zf(det, body, floor):
    if body is None:
        return 0.0
    z, n = det(body)
    return z if n >= floor else 0.0


hb = {atk: [row[0]["body"] for row in human["attacks"][atk]] for atk in ("identity", "combo")}
print("\n## Head-free norm detector on the same samples (floors 20 and 5)\n")
print("| head | scoring | pass@1 | clean f20 | combo f20 | clean f5 | combo f5 |\n| --- | --- | --- | --- | --- | --- | --- |")
for c in order:
    if c.startswith("ct"):
        continue  # the budget-test heads use a different green rule; the norm detector does not apply
    bodies = {atk: [] for atk in ("identity", "combo")}
    for i, p in enumerate(probs):
        for comp in cells[c]["gens"][i]:
            prog = A.program("humaneval", p, comp)
            bodies["identity"].append(A.body_text(prog, p["entry"]))
            bodies["combo"].append(A.body_text(A.attack("combo", prog), p["entry"]))
    for sc, det in dets.items():
        out = []
        for floor in (20, 5):
            for atk in ("identity", "combo"):
                pos = np.array([zf(det, b, floor) for b in bodies[atk]])
                neg = np.array([zf(det, b, floor) for b in hb[atk]])
                out.append((floor, atk, auroc(pos, neg)))
        g = {(f, a): v for f, a, v in out}
        print(f"| {c} | {sc} | {cells[c]['summary']['pass1']:.1f} | {g[(20, 'identity')]:.3f} | {g[(20, 'combo')]:.3f} | "
              f"{g[(5, 'identity')]:.3f} | {g[(5, 'combo')]:.3f} |", flush=True)
