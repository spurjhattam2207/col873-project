"""z-scores of a trained head on text with no watermark: human canonical solutions and base-model samples."""
import json
import statistics as st
import sys

import torch

sys.path.insert(0, ".")
from transformers import AutoTokenizer
from src import evalgen, head as H, headwm

torch.set_num_threads(8)
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
cache = json.load(open("results/raw/opencoder_base_n5.json"))
ck = sys.argv[1]
name = sys.argv[2]
sd = torch.load(ck, map_location="cpu")
sd = sd.get("head", sd)
head = H.Head(sd["wte.weight"].shape[0], 2)
head.load_state_dict(sd)
head.eval()
out = {}
for task in ("humaneval", "mbpp"):
    probs, _ = evalgen.load_task(task)
    sets = {
        # completion only: the HumanEval prompt is human text and not part of what a watermark would be on
        "human": [("\n" + p["canonical"]) if task == "humaneval" else p["canonical"] for p in probs],
        "model": [g[0] for g in cache[task]["gens"]],
    }
    for k, texts in sets.items():
        for dd in (False, True):
            zs, ts = [], []
            for t in texts:
                ids = tok.encode(t, add_special_tokens=False)
                r = headwm.detect(head, ids, 0.5, 0.5, dedupe=dd)
                zs.append(r["z"]); ts.append(r["T"])
            res = dict(n=len(zs), mean_z=st.mean(zs), sd=st.pstdev(zs), frac_gt4=sum(z > 4 for z in zs) / len(zs),
                       mean_T=st.mean(ts), frac_T0=sum(t == 0 for t in ts) / len(ts))
            out[f"{task}/{k}/dedupe{int(dd)}"] = res
            print(name, task, k, "dedupe", int(dd), json.dumps({a: round(b, 3) for a, b in res.items()}), flush=True)
json.dump(out, open(f"results/raw/audit_{name}_comp.json", "w"), indent=1)
