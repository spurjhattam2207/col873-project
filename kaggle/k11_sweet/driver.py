"""One forward pass of OpenCoder-1.5B-Instruct over (problem prompt + body); returns token ids and next-token entropies."""
import json
import math
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "infly/OpenCoder-1.5B-Instruct"
from src import evalgen

items = json.load(open("/kaggle/working/inputs.json"))
prompts = [pr["prompt"] for pr in evalgen.load_task("humaneval")[0]]
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
lm = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, attn_implementation="sdpa",
                                          trust_remote_code=True).cuda().eval()
out, t0 = {}, time.time()
for n, it in enumerate(items):
    p = tok(prompts[it["i"]], add_special_tokens=True)["input_ids"]
    b = tok(it["body"], add_special_tokens=False)["input_ids"]
    ids = torch.tensor([p + b]).cuda()
    with torch.no_grad():
        lg = lm(ids).logits[0, len(p) - 1:len(p) - 1 + len(b)].float()
    lp = torch.log_softmax(lg, -1)
    ent = (-(lp.exp() * lp).sum(-1)).cpu().tolist()  # entropy of the distribution that predicts each body token
    out[str(it["u"])] = dict(ids=b, ent=[round(e, 4) for e in ent])
    if n % 500 == 0:
        print(n, "of", len(items), round(time.time() - t0), "s", flush=True)
json.dump(out, open("/kaggle/working/k11_sweet.json", "w"))
print("done", len(out), round(time.time() - t0), "s", flush=True)
