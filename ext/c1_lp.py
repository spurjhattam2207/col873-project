"""Mean token log-prob of each C1 sample under the unbiased Qwen chat model (same chat prefix as generation). usage: python -m ext.c1_lp"""
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ext import common as C, gen

M = os.environ.get("QWEN_DIR", "Qwen/Qwen2.5-Coder-1.5B-Instruct")
dev = "mps"
tok = AutoTokenizer.from_pretrained(M)
lm = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float16).to(dev).eval()
done = set()
if os.path.exists("results_ext/raw/c1_lp.jsonl"):
    done = {(r["key"], r["id"], r["j"]) for r in map(json.loads, open("results_ext/raw/c1_lp.jsonl"))}
byid = {p["id"]: p for p in C.probs()}
with open("results_ext/raw/c1_lp.jsonl", "a") as f:
    for c in ("kgw_d2", "kgw_d3"):
        for r in C.read_gz(f"results_ext/raw/c1_{c}.jsonl.gz"):
            pre = tok(gen.build_prefix(tok, byid[r["id"]]["prompt"], True), add_special_tokens=False)["input_ids"]
            for j, s in enumerate(r["samples"]):
                if (c, r["id"], j) in done:
                    continue
                ids = tok(s, add_special_tokens=False)["input_ids"][:512]
                if not ids:
                    lp = -20.0
                else:
                    with torch.no_grad():
                        lg = lm(torch.tensor([pre + ids], device=dev)).logits[0, len(pre) - 1:len(pre) - 1 + len(ids)].float()
                    lp = float(torch.log_softmax(lg, -1).gather(1, torch.tensor(ids, device=dev)[:, None]).mean())
                f.write(json.dumps(dict(key=c, id=r["id"], j=j, lp=round(lp, 5))) + "\n")
