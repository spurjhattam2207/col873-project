"""SFT the watermark head on the cached MBPP-train text (canonical + opencoder samples)."""
import json
import sys
import time

import torch

sys.path.insert(0, ".")
from src import head as H

epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 40
out = sys.argv[2] if len(sys.argv) > 2 else "results/raw/head_sft.pt"
d = json.load(open("results/raw/sft_data.json"))
W, T, E = H.build_examples(d["recs"], C=2)
torch.manual_seed(0)
m = H.Head(d["vocab"], 2)
t0 = time.time()
best = [1e9]


def log(h):
    print(json.dumps(h), round(time.time() - t0), "s", flush=True)
    if h["val"] < best[0]:
        best[0] = h["val"]
        torch.save(m.state_dict(), out)


H.train_sft(m, W, T, E, epochs=epochs, bs=256, lr=2e-4, log=log)
print("best val", best[0])
