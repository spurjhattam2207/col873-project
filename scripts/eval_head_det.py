"""Detection of head-watermarked generations against unwatermarked ones (cached base samples) and human code."""
import json
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

sys.path.insert(0, ".")
from src import evalgen, head as H, headwm

torch.set_num_threads(8)
ck, evalf, name = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
base = json.load(open("results/raw/opencoder_base_n5.json"))
ev = json.load(open(evalf))
sd = torch.load(ck, map_location="cpu")
sd = sd.get("head", sd)
head = H.Head(sd["wte.weight"].shape[0], 2)
head.load_state_dict(sd)
head.eval()


def zlist(task, probs, comps):
    out = []
    for p, cs in zip(probs, comps):
        for c in cs:
            ids = tok.encode(c, add_special_tokens=False)  # completion only, the prompt is human text
            out.append(headwm.detect(head, ids, 0.5, 0.5)["z"])
    return np.array(out)


def tpr_at(pos, neg, fpr):
    thr = np.quantile(neg, 1 - fpr)
    return float((pos > thr).mean())


rng = np.random.default_rng(0)
res = {}
for task in ("humaneval", "mbpp"):
    probs, _ = evalgen.load_task(task)
    n = len(probs)
    # one sample per problem keeps the three sets the same size and the resampling over problems simple
    pos = zlist(task, probs, [g[:1] for g in ev[task]["gens"]])
    neg = zlist(task, probs, [g[:1] for g in base[task]["gens"]])
    hum = zlist(task, probs, [["\n" + p["canonical"] if task == "humaneval" else p["canonical"]] for p in probs])
    r = {}
    for nm, ng in (("model_neg", neg), ("human_neg", hum)):
        y = np.r_[np.ones(n), np.zeros(n)]
        s = np.r_[pos, ng]
        au = roc_auc_score(y, s)
        bs = []
        for _ in range(1000):
            ix = rng.integers(0, n, n)
            bs.append(roc_auc_score(np.r_[np.ones(n), np.zeros(n)], np.r_[pos[ix], ng[ix]]))
        r[nm] = dict(auroc=au, ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                     tpr1=tpr_at(pos, ng, 0.01), tpr5=tpr_at(pos, ng, 0.05))
    r["mean_z"] = dict(wm=float(pos.mean()), model=float(neg.mean()), human=float(hum.mean()))
    r["frac_gt4"] = dict(wm=float((pos > 4).mean()), model=float((neg > 4).mean()), human=float((hum > 4).mean()))
    res[task] = r
    print(name, task, json.dumps(r), flush=True)
json.dump(res, open(f"results/raw/det_{name}_comp.json", "w"), indent=1)
