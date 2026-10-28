"""Detection of keyed-partition generations (kernel col873-keyed-eval) against cached base samples and human code."""
import json
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

sys.path.insert(0, ".")
from src import evalgen, head as H, keyed

torch.set_num_threads(8)
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
sd = torch.load(sys.argv[1], map_location="cpu")
head = H.Head(sd["wte.weight"].shape[0], 2)
head.load_state_dict(sd)
head.eval()
sweep = json.load(open(sys.argv[2]))
base = json.load(open("results/raw/opencoder_base_n5.json"))["humaneval"]
probs, _ = evalgen.load_task("humaneval")
n = len(probs)
rng = np.random.default_rng(0)


def zs(texts, m, dd=True, thr=0.5):
    return np.array([keyed.detect_keyed(head, tok.encode(t, add_special_tokens=False), m=m, thr=thr, dedupe=dd)["z"] for t in texts])


# completions only, as in scripts/wllm_eval.py: the prompt is human text and would dilute z
neg_txt = [g[0] for g in base["gens"]]
hum_txt = ["\n" + p["canonical"] for p in probs]
negs = {}
rows = []
for name, v in sweep.items():
    parts = name.split("_")
    m = int(parts[0][1:])
    thr = float(parts[2][1:]) if len(parts) > 2 else 0.5
    if (m, thr) not in negs:
        negs[(m, thr)] = (zs(neg_txt, m, thr=thr), zs(hum_txt, m, thr=thr))
    pos = zs([g[0] for g in v["gens"]], m, thr=thr)
    r = dict(config=name, pass1=v["summary"]["pass1"], mean_z=float(pos.mean()), frac_gt4=float((pos > 4).mean()))
    for nm, ng in zip(("model_neg", "human_neg"), negs[(m, thr)]):
        y = np.r_[np.ones(n), np.zeros(n)]
        s = np.r_[pos, ng]
        bs = [roc_auc_score(y, np.r_[pos[ix], ng[ix]]) for ix in (rng.integers(0, n, n) for _ in range(500))]
        r[nm] = dict(auroc=roc_auc_score(y, s), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                     tpr1=float((pos > np.quantile(ng, 0.99)).mean()), tpr5=float((pos > np.quantile(ng, 0.95)).mean()))
    r["null_mean_z"] = [float(negs[(m, thr)][0].mean()), float(negs[(m, thr)][1].mean())]
    rows.append(r)
    print(name, json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items() if k in ("pass1", "mean_z", "frac_gt4")}),
          "auroc model", round(r["model_neg"]["auroc"], 3), "human", round(r["human_neg"]["auroc"], 3),
          "tpr1", round(r["model_neg"]["tpr1"], 3), flush=True)
json.dump(rows, open(sys.argv[3], "w"), indent=1)
