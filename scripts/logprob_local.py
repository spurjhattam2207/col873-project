"""Mean token log-probability of every saved K1 completion under the unbiased language model (Apple GPU or CPU).

A cheap quality proxy for best-of-k: a sample the model finds likely is more often correct. One forward pass per completion
over (problem prompt + completion). usage: python scripts/logprob_local.py kgw_d2.0 kgw_d1.0 ...
Writes results/raw/logprobs_<cell>.json = [[mean log-prob per sample] per problem].
"""
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, ".")
from src import evalgen

dev = "mps" if torch.backends.mps.is_available() else "cpu"
MODEL = "infly/OpenCoder-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
lm = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16 if dev == "mps" else torch.float32,
                                          trust_remote_code=True).to(dev).eval()
probs, _ = evalgen.load_task("humaneval")
k1 = {}
for g in (0, 1):
    k1.update(json.load(open(f"results/raw/k1/k1_{g}.json")))
for cell in sys.argv[1:]:
    out, t0 = [], time.time()
    for i, p in enumerate(probs):
        pr = tok(p["prompt"], add_special_tokens=True)["input_ids"]
        row = []
        for comp in k1[cell]["gens"][i]:
            c = tok(comp, add_special_tokens=False)["input_ids"]
            if not c:
                row.append(-20.0)
                continue
            ids = torch.tensor([pr + c]).to(dev)
            with torch.no_grad():
                lg = lm(ids).logits[0, len(pr) - 1:len(pr) - 1 + len(c)].float()
            lp = torch.log_softmax(lg, -1).gather(1, torch.tensor(c).to(dev)[:, None]).squeeze(1)
            row.append(float(lp.mean()))
        out.append(row)
        if i % 20 == 0:
            print(cell, i, "of", len(probs), round(time.time() - t0), "s", flush=True)
    json.dump(out, open(f"results/raw/logprobs_{cell}.json", "w"))
    print("done", cell, round(time.time() - t0), "s", flush=True)
