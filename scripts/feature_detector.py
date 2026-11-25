"""Learned combination of detector statistics, trained on paraphrase prompt A and tested on prompt B.

Features per body: z and scored pairs for KGW-norm (all classes, structural) and for h=0 class lists, plus length.
Train: problems 0-81, K2 (prompt A): KGW-norm samples vs human, paraphrased. Test: problems 82-163, K2d (prompt B),
KGW-norm `first` picks vs human. AUROC against the single z detectors, bootstrap CI over problems.
usage: python scripts/feature_detector.py > results/feature_detector.md
"""
import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import attack_eval as A
from attack_report import auroc
from src import evalgen, norm
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
vocab = norm.NormVocab(tok)
probs, _ = evalgen.load_task("humaneval")
entry = {p["id"]: p["entry"] for p in probs}
rng = np.random.default_rng(0)


def feats(body):
    ids = tok.encode(body, add_special_tokens=False)
    f = []
    for h, v in ((1, "all"), (1, "struct"), (0, "all")):
        r = norm.detect_norm(vocab, ids, h=h, variant=v)
        f += [r["z"] if r["n"] else 0.0, np.log1p(r["n"])]
    return f + [np.log1p(len(ids))]


def load(path, keys):
    out = []
    for r in json.load(open(path))["rows"]:
        k = r["key"]
        if k in keys and r["code"]:
            b = A.body_text(r["code"], entry[r["id"]])
            if b:
                out.append((r["id"], int(k != "human"), feats(b)))
    return out


ids_all = [p["id"] for p in probs]
tr_ids, te_ids = set(ids_all[:82]), set(ids_all[82:164])
train = [x for x in load("results/raw/k2/k2_paraphrase.json", {"human", "knorm_d3.0"}) if x[0] in tr_ids]
test = [x for x in load("results/raw/k2d/k2d_paraphrase.json", {"human", "knorm_first"}) if x[0] in te_ids]
Xtr, ytr = np.array([x[2] for x in train]), np.array([x[1] for x in train])
Xte, yte, pid = np.array([x[2] for x in test]), np.array([x[1] for x in test]), np.array([x[0] for x in test])
clf = LogisticRegression(C=1.0, max_iter=1000).fit((Xtr - Xtr.mean(0)) / (Xtr.std(0) + 1e-9), ytr)
score = clf.decision_function((Xte - Xtr.mean(0)) / (Xtr.std(0) + 1e-9))
print("# Learned feature detector (train: prompt A, problems 0-81; test: prompt B, problems 82-163)\n")
print(f"train {len(train)} bodies, test {len(test)} bodies.\n")
print("| detector | AUROC [95% CI over test problems] |\n| --- | --- |")
uniq = sorted(te_ids)
for name, s in (("norm all z (h=1)", Xte[:, 0]), ("norm struct z", Xte[:, 2]), ("norm all z (h=0)", Xte[:, 4]), ("learned combination", score)):
    bs = []
    for _ in range(1000):
        pick = set(rng.choice(uniq, len(uniq)))
        m = np.isin(pid, list(pick))
        if yte[m].min() != yte[m].max():
            bs.append(auroc(s[m & (yte == 1)], s[m & (yte == 0)]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"| {name} | {auroc(s[yte == 1], s[yte == 0]):.3f} [{lo:.3f}, {hi:.3f}] |", flush=True)
