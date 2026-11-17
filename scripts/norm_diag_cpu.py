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
ap.add_argument("--all", action="store_true", help="bias and score all tokens, not only structural")
a = ap.parse_args()

M = "infly/OpenCoder-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(M, torch_dtype=torch.float32, trust_remote_code=True).eval()
vocab = norm.NormVocab(tok)
probs, stop = evalgen.load_task("humaneval", a.limit)
torch.manual_seed(0)
G = N = 0
for p in probs:
    enc = tok(p["prompt"], return_tensors="pt")
    plen = enc["input_ids"].shape[1]
    proc = norm.NormProcessor(vocab, plen, delta=a.delta, struct_only=not a.all)
    with torch.no_grad():
        out = model.generate(**enc, do_sample=True, temperature=0.2, top_p=0.95, max_new_tokens=a.max_new,
                             stop_strings=stop, tokenizer=tok, logits_processor=LogitsProcessorList([proc]),
                             pad_token_id=tok.eos_token_id)
    ids = out[0, plen:].tolist()
    for variant in (("all",) if a.all else ("struct", "all")):
        r = norm.detect_norm(vocab, ids, variant=variant)
        print(p["id"], variant, r, flush=True)
        if variant == ("all" if a.all else "struct"):
            G, N = G + r["green"], N + r["n"]
print("green rate", G, N, G / max(N, 1))
