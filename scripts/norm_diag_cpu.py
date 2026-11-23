"""CPU check of KGW-norm on a real model: green rate of the generated text at a given delta.

A rate near 0.5 at a huge delta means generation and detection disagree; near 1 means they agree.
usage: python scripts/norm_diag_cpu.py --delta 10 --limit 3
"""
import argparse
import sys

sys.path.insert(0, ".")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

from src import evalgen, norm

ap = argparse.ArgumentParser()
ap.add_argument("--delta", type=float, default=10.0)
ap.add_argument("--limit", type=int, default=3)
ap.add_argument("--max-new", type=int, default=120)
ap.add_argument("--bias", choices=["struct", "all"], default="struct", help="which token classes get the bias")
a = ap.parse_args()

M = "infly/OpenCoder-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(M, torch_dtype=torch.float32, trust_remote_code=True).eval()
vocab = norm.NormVocab(tok)
probs, stop = evalgen.load_task("humaneval", a.limit)
torch.manual_seed(0)
G, N, P = {"struct": 0, "all": 0}, {"struct": 0, "all": 0}, 0
for p in probs:
    enc = tok(p["prompt"], return_tensors="pt")
    plen = enc["input_ids"].shape[1]
    proc = norm.NormProcessor(vocab, plen, delta=a.delta, struct_only=a.bias == "struct")
    with torch.no_grad():
        out = model.generate(**enc, do_sample=True, temperature=0.2, top_p=0.95, max_new_tokens=a.max_new,
                             stop_strings=stop, tokenizer=tok, logits_processor=LogitsProcessorList([proc]),
                             pad_token_id=tok.eos_token_id)
    ids = out[0, plen:].tolist()
    comp = evalgen.cut_at_stop(tok.decode(ids, skip_special_tokens=True), stop)
    ok = evalgen.run_one(evalgen.full_program("humaneval", p, comp))
    rs = {v: norm.detect_norm(vocab, tok.encode(comp, add_special_tokens=False), variant=v) for v in ("struct", "all")}
    print(p["id"], "pass", ok, {v: (r["green"], r["n"]) for v, r in rs.items()}, flush=True)
    P += ok
    for v, r in rs.items():
        G[v] += r["green"]
        N[v] += r["n"]
print(f"bias={a.bias} delta={a.delta} pass {P}/{len(probs)}", {v: f"{G[v]}/{N[v]}={G[v] / max(N[v], 1):.3f}" for v in G})
