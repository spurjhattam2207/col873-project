"""MBPP-test generation for OpenCoder-1.5B-Instruct on a Colab T4: base, KGW at three deltas and KGW-norm, n=2.
Run through scripts/make_colab_script.py (embeds src/) and `colab exec`. Writes /content/out/colab_mbpp.json after each cell."""
import json
import os
import subprocess
import sys
import time

for pkg in ("datasets", "pygments"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)
os.environ["WM_DEVICE"] = "cuda"
from transformers import AutoTokenizer

from src import evalgen, kgw, norm

MODEL = "infly/OpenCoder-1.5B-Instruct"
CELLS = os.environ.get("CELLS", "base,kgw_d1.0,kgw_d2.0,kgw_d3.0,knorm_d3.0").split(",")
N, BS = 2, 16
os.makedirs("/content/out", exist_ok=True)
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
vocab = norm.NormVocab(tok)
probs, stop = evalgen.load_task("mbpp")
path = "/content/out/colab_mbpp_" + "_".join(CELLS) + ".json"
out = json.load(open(path)) if os.path.exists(path) else {}
for cell in CELLS:
    if cell in out:
        continue
    kind, _, d = cell.partition("_d")

    def mk(plen, kind=kind, d=d):
        from transformers import LogitsProcessorList as L
        if kind == "kgw":
            return L([kgw.KGWProcessor(evalgen.LAST_VOCAB, delta=float(d))])
        return L([norm.NormProcessor(vocab, plen, delta=float(d), struct_only=False)])
    mk.wants_plen = True
    t0 = time.time()
    gens, perf = evalgen.generate(MODEL, "mbpp", probs, stop, N, 0.2, 512, BS, make_processors=None if kind == "base" else mk)
    comps = [gens[i] for i in range(len(probs))]
    res, syn = evalgen.score("mbpp", probs, comps)
    s = evalgen.summarize(res, syn)
    print(cell, json.dumps(s), round(time.time() - t0), "s", flush=True)
    out[cell] = dict(summary=s, gens=comps, passed=res, n=N, ids=[p["id"] for p in probs], perf=perf, vocab=evalgen.LAST_VOCAB)
    json.dump(out, open(path, "w"))
print("ALL DONE", flush=True)
