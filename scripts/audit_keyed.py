"""Calibration of the keyed partition on text that never used the key (human code, base-model samples)."""
import json
import statistics as st
import sys

import torch
from transformers import AutoTokenizer

sys.path.insert(0, ".")
from src import evalgen, head as H, keyed

torch.set_num_threads(8)
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
cache = json.load(open("results/raw/opencoder_base_n5.json"))
sd = torch.load(sys.argv[1], map_location="cpu")
sd = sd.get("head", sd)
head = H.Head(sd["wte.weight"].shape[0], 2)
head.load_state_dict(sd)
head.eval()
out = {}
for task in ("humaneval", "mbpp"):
    probs, _ = evalgen.load_task(task)
    sets = {"human": [evalgen.code_only(task, p, p["canonical"]) if task == "humaneval" else p["canonical"] for p in probs],
            "model": [evalgen.code_only(task, p, g[0]) for p, g in zip(probs, cache[task]["gens"])]}
    enc = {k: [tok.encode(t, add_special_tokens=False) for t in v] for k, v in sets.items()}
    for m in (4, 16, 64):
        for k, E in enc.items():
            rs = [keyed.detect_keyed(head, ids, m=m, dedupe=True) for ids in E]
            zs = [r["z"] for r in rs if r["T"] >= 5]
            Tt = sum(r["T"] for r in rs)
            res = dict(m=m, n=len(zs), mean_z=st.mean(zs), sd=st.pstdev(zs), frac_gt4=sum(z > 4 for z in zs) / len(zs),
                       green_frac=sum(r["green"] for r in rs) / max(Tt, 1), mean_T=Tt / len(rs))
            out[f"{task}/{k}/m{m}"] = res
            print(task, k, json.dumps({a: round(b, 3) for a, b in res.items()}), flush=True)
json.dump(out, open("results/raw/audit_keyed.json", "w"), indent=1)
