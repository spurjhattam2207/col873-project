"""Best-of-k selection on the RL heads (K10), against KGW at low delta under the same selection (K1, default key).

Does the head that learned where to bias give a better pass@1 / detection frontier once the strongest of k samples is chosen?
Robust pick (highest min of clean z and combined-attack z), floor 5, mean over 30 random subsets of the 10 samples per
problem. RL heads are scored by the head-free norm detector (structural and all-class); KGW by its own detector.
usage: python scripts/rl_select.py > results/rl_select.md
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

FLOOR, REPS, KS = 5, 30, (1, 3, 5, 10)
A.MIN_TOK = 0
rng = np.random.default_rng(0)
probs, _ = evalgen.load_task("humaneval")
n_prob = len(probs)
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
human = json.load(open("results/raw/attack_he_human.json"))
k10 = {}
for g in (0, 1):
    k10.update(json.load(open(f"results/raw/k10/k10_{g}.json")))
import glob
for f in sorted(glob.glob("results/raw/k10b/rlgen_*.json")):  # idea A seeds 3 and 4, generated on Colab
    k10.update(json.load(open(f)))
k1 = {}
for g in (0, 1):
    k1.update(json.load(open(f"results/raw/k1/k1_{g}.json")))
# (label, source dict, cell, detector spec)
plan = [("A, 200 steps", k10, "A_200", "norm:struct"), ("A, 200 steps", k10, "A_200", "norm:all"),
        ("A seed 2, 200 steps", k10, "A_s2_200", "norm:struct"), ("A seed 2, 200 steps", k10, "A_s2_200", "norm:all"),
        ("A seed 3, 200 steps", k10, "A_s3_200", "norm:struct"), ("A seed 3, 200 steps", k10, "A_s3_200", "norm:all"),
        ("A seed 4, 200 steps", k10, "A_s4_200", "norm:struct"), ("A seed 4, 200 steps", k10, "A_s4_200", "norm:all"),
        ("C, 200 steps", k10, "C_200", "norm:struct"), ("C, 200 steps", k10, "C_200", "norm:all"),
        ("SFT head, switch on", k10, "sft_0", "norm:struct"), ("SFT head, switch on", k10, "sft_0", "norm:all"),
        ("KGW d1", k1, "kgw_d1.0", "kgw"), ("KGW d2", k1, "kgw_d2.0", "kgw")]
print("# Best-of-k on the RL heads vs KGW at low delta (HumanEval, OpenCoder-1.5B-Instruct, floor 5)\n")
print("Robust pick among k random samples of the 10 per problem (mean of 30 subsets); AUROC vs human on clean and "
      "combined-attack text; k=1 is an unselected sample. RL heads and the SFT head use the head-free norm detector "
      "(`struct` scores structural tokens, `all` every class); KGW uses its own detector. KGW is on the default key.\n")
print("| method | detector | k | pass@1 | clean | combo |\n| --- | --- | --- | --- | --- | --- |")
detcache = {}
rows = []
for label, src, cell, spec in plan:
    if cell not in src:
        continue
    det = detcache.setdefault(spec, A.make_detector(spec, tok))
    g = src[cell]
    passed = np.array(g["passed"], float)

    def z(comp, prob, atk):
        b = A.body_text(A.attack(atk, A.program("humaneval", prob, comp)), prob["entry"])
        if b is None:
            return 0.0
        zz, n = det(b)
        return zz if n >= FLOOR else 0.0

    S = np.array([[[z(c, probs[i], a) for a in ("identity", "combo")] for c in g["gens"][i][:10]] for i in range(n_prob)])
    hz = {a: np.array([(lambda zn: zn[0] if zn[1] >= FLOOR else 0.0)(det(row[0]["body"])) if row[0]["body"] else 0.0
                       for row in human["attacks"][a]]) for a in ("identity", "combo")}
    ar = np.arange(n_prob)
    for k in KS:
        res = []
        for _ in range(REPS):
            sel = []
            for i in range(n_prob):
                sub = rng.choice(10, k, replace=False)
                sel.append(sub[int(np.argmax(np.minimum(S[i, sub, 0], S[i, sub, 1])))])
            res.append((100 * passed[ar, sel].mean(), auroc(S[ar, sel, 0], hz["identity"]), auroc(S[ar, sel, 1], hz["combo"])))
        m = np.mean(res, 0)
        print(f"| {label} | {spec.split(':')[-1]} | {k} | {m[0]:.1f} | {m[1]:.3f} | {m[2]:.3f} |", flush=True)
        rows.append((label, spec.split(":")[-1], k, m))

# mean and spread over the idea A seeds (structural scoring), the comparison that decides whether the gain is real
print("\n## Idea A over seeds (structural scoring)\n")
print("| k | seeds | pass@1 mean (sd) | clean mean (sd) | combo mean (sd) |\n| --- | --- | --- | --- | --- |")
for k in KS:
    sel = [r[3] for r in rows if r[0].startswith("A") and r[1] == "struct" and r[2] == k]
    if sel:
        a = np.array(sel)
        print(f"| {k} | {len(sel)} | {a[:, 0].mean():.1f} ({a[:, 0].std():.1f}) | {a[:, 1].mean():.3f} ({a[:, 1].std():.3f}) | {a[:, 2].mean():.3f} ({a[:, 2].std():.3f}) |")
