"""Local version of kaggle/k11_sweet/driver.py: entropies of the K1 SWEET bodies on the Apple GPU (or CPU).
usage: python scripts/sweet_entropy_local.py   (writes results/raw/k11/k11_sweet.json)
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
items = json.load(open("kaggle/k11_sweet/inputs.json"))
prompts = [pr["prompt"] for pr in evalgen.load_task("humaneval")[0]]
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
lm = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16 if dev == "mps" else torch.float32,
                                          trust_remote_code=True).to(dev).eval()
out, t0 = {}, time.time()
for n, it in enumerate(items):
    p = tok(prompts[it["i"]], add_special_tokens=True)["input_ids"]
    b = tok(it["body"], add_special_tokens=False)["input_ids"]
    ids = torch.tensor([p + b]).to(dev)
    with torch.no_grad():
        lg = lm(ids).logits[0, len(p) - 1:len(p) - 1 + len(b)].float()
    lp = torch.log_softmax(lg, -1)
    ent = (-(lp.exp() * lp).sum(-1)).cpu().tolist()
    out[str(it["u"])] = dict(ids=b, ent=[round(e, 4) for e in ent])
    if n % 200 == 0:
        print(n, "of", len(items), round(time.time() - t0), "s", dev, flush=True)
os.makedirs("results/raw/k11", exist_ok=True)
json.dump(out, open("results/raw/k11/k11_sweet.json", "w"))
print("done", len(out), round(time.time() - t0), "s", flush=True)
