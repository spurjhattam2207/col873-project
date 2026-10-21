"""AUROC / TPR@FPR for the WLLM delta sweep on HumanEval, from the cached kernel output.

Positives: z of watermarked generations (computed in the kernel, h=1, dedupe).
Negatives: (a) unwatermarked opencoder generations (the n=5 base cache),
(b) canonical human solutions. Same tokenizer and detector for all.
"""
import json
import random
import sys

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, ".")
from transformers import AutoTokenizer
from src import evalgen, kgw

tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
V = 96640  # output vocab of the model; only the hash domain, any fixed value works for the null
sweep = json.load(open("results/raw/wllm_humaneval.json"))
base = json.load(open("results/raw/opencoder_base_n5.json"))["humaneval"]
probs, _ = evalgen.load_task("humaneval")


def zlist(texts):
    out = []
    for t in texts:
        ids = tok.encode(t, add_special_tokens=False)
        r = kgw.detect_ids(ids, V, h=1, dedupe=True)
        out.append(r["z"] if r["n"] >= 20 else None)
    return out


neg_gen = [z for z in zlist([g for gs in base["gens"] for g in gs]) if z is not None]
neg_human = [z for z in zlist(["\n" + p["canonical"] for p in probs]) if z is not None]


def metrics(pos, neg, rng):
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    s = np.r_[pos, neg]
    auc = roc_auc_score(y, s)
    fpr, tpr, _ = roc_curve(y, s)
    t1 = tpr[fpr <= 0.01].max()
    t5 = tpr[fpr <= 0.05].max()
    bs = []
    for _ in range(500):
        p = rng.choice(pos, len(pos)); n = rng.choice(neg, len(neg))
        bs.append(roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n]))
    return auc, t1, t5, np.percentile(bs, [2.5, 97.5])


rng = np.random.default_rng(0)
rows = []
print(f"neg gens scored {len(neg_gen)}/{sum(len(g) for g in base['gens'])}, neg human {len(neg_human)}/{len(probs)}")
for r in sweep["rows"]:
    d = str(r["delta"])
    zs = sweep["dump"][d]["z"]
    pos = np.array([z for z in zs if z is not None])
    passed = [p for ps in sweep["dump"][d]["passed"] for p in ps]
    cov = len(pos) / len(zs)
    for name, neg in (("gen", neg_gen), ("human", neg_human)):
        auc, t1, t5, ci = metrics(pos, np.array(neg), rng)
        rows.append((r["delta"], name, r["pass1"], cov, float(pos.mean()), auc, ci[0], ci[1], t1, t5,
                     float((pos > 4).mean())))
print("delta neg   pass@1 scored  mean_z  AUROC [95% CI]       TPR@1% TPR@5% frac z>4")
for d, name, p1, cov, mz, auc, lo, hi, t1, t5, f4 in rows:
    print(f"{d:>4} {name:5s} {p1:6.1f} {cov:6.2f} {mz:7.2f}  {auc:.3f} [{lo:.3f},{hi:.3f}]  {t1:.3f}  {t5:.3f}  {f4:.3f}")
json.dump(rows, open("results/wllm_humaneval_rows.json", "w"))
