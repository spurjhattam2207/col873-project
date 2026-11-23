import glob
import json
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = next(p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if "llama" in p.lower())
path = path.rsplit("/", 1)[0]
data = json.load(open("/kaggle/working/inputs.json"))
tok = AutoTokenizer.from_pretrained(path)
tok.pad_token = tok.pad_token or tok.eos_token
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16, device_map="auto").eval()
torch.manual_seed(0)
rows = data["rows"]
order = sorted(range(len(rows)), key=lambda i: len(rows[i]["program"]))
out, BS, t0 = {}, 8, time.time()
for b in range(0, len(order), BS):
    idx = order[b:b + BS]
    msgs = [tok.apply_chat_template([{"role": "user", "content": data["prompt"].replace("{code}", rows[i]["program"])}],
                                    tokenize=False, add_generation_prompt=True) for i in idx]
    enc = tok(msgs, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        g = model.generate(**enc, do_sample=True, temperature=0.2, top_p=0.95, max_new_tokens=768,
                           pad_token_id=tok.pad_token_id)
    for i, t in zip(idx, tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
        m = re.search(r"```(?:python)?\n(.*?)```", t, re.S)
        out[i] = dict(key=rows[i]["key"], id=rows[i]["id"], raw=t, code=m.group(1) if m else None)
    print(b + len(idx), "of", len(rows), round(time.time() - t0), "s", flush=True)
json.dump(dict(model=path, rows=[out[i] for i in range(len(rows))]), open("/kaggle/working/k2b_paraphrase.json", "w"))
