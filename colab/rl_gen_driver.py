"""Ten HumanEval samples per problem from one RL head (B-norm policy) on a Colab T4, for best-of-k selection.
Env: HEAD_NAME (e.g. A_s3_200), HEAD_PATH (uploaded head). Writes /content/out/rlgen_<HEAD_NAME>.json."""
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
import torch
from transformers import AutoTokenizer, LogitsProcessorList

from src import evalgen, head as H, norm, rl_norm

MODEL = "infly/OpenCoder-1.5B-Instruct"
NAME, PATH = os.environ["HEAD_NAME"], os.environ["HEAD_PATH"]
if not os.path.exists(PATH):  # the head arrives as 40 MB pieces (Colab's upload endpoint rejects one 470 MB file)
    import glob
    with open(PATH, "wb") as out:
        for piece in sorted(glob.glob(f"/content/parts/{NAME}.part_*")):
            out.write(open(piece, "rb").read())
N, BS, DELTA, THR, M, KEY = 10, 4, 2.0, 0.5, 64, 15485863
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
vocab = norm.NormVocab(tok)
probs, stop = evalgen.load_task("humaneval")
sd = torch.load(PATH, map_location="cuda")
sd = sd.get("head", sd)
head = H.Head(sd["wte.weight"].shape[0], 2).cuda()
head.load_state_dict(sd)
head.eval()
cache = {}


def mk(plen):
    if "c" not in cache:
        cache["c"] = rl_norm.GreenCache(vocab, KEY, 0.5, evalgen.LAST_VOCAB, torch.device("cuda"))
    return LogitsProcessorList([rl_norm.NormHeadProcessor(head, vocab, cache["c"], plen, M, DELTA, THR)])


mk.wants_plen = True
t0 = time.time()
gens, perf = evalgen.generate(MODEL, "humaneval", probs, stop, N, 0.2, 512, BS, make_processors=mk)
comps = [gens[i] for i in range(len(probs))]
res, syn = evalgen.score("humaneval", probs, comps)
s = evalgen.summarize(res, syn)
print(NAME, json.dumps(s), round(time.time() - t0), "s", flush=True)
os.makedirs("/content/out", exist_ok=True)
json.dump({NAME: dict(mode="A", summary=s, gens=comps, passed=res, n=N, ids=[p["id"] for p in probs])},
          open(f"/content/out/rlgen_{NAME}.json", "w"))
