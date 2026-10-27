"""Does the MBPP green-fraction excess in audit_keyed move with the key? (common pairs repeat across documents)"""
import statistics as st
import sys

import torch
from transformers import AutoTokenizer

sys.path.insert(0, ".")
from src import evalgen, head as H, keyed

torch.set_num_threads(8)
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
sd = torch.load("results/raw/grpo_run1/head_sft.pt", map_location="cpu")
head = H.Head(sd["wte.weight"].shape[0], 2)
head.load_state_dict(sd)
head.eval()
probs, _ = evalgen.load_task("mbpp")
E = [tok.encode(p["canonical"], add_special_tokens=False) for p in probs]
for key in (1, 2, 3, 4, 5, 6, 7, 8):
    rs = [keyed.detect_keyed(head, ids, m=16, key=key * 104729, dedupe=True) for ids in E]
    T = sum(r["T"] for r in rs)
    zs = [r["z"] for r in rs if r["T"] >= 5]
    print("key", key, "green_frac", round(sum(r["green"] for r in rs) / T, 3), "mean z", round(st.mean(zs), 2),
          "frac z>4", sum(z > 4 for z in zs) / len(zs), flush=True)
