"""KGW z-scores on text that has no watermark: model generations and human code."""
import json
import statistics as st
import sys

sys.path.insert(0, ".")
from transformers import AutoTokenizer
from src import evalgen, kgw

tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
cache = json.load(open("results/raw/opencoder_base_n5.json"))


def zs(texts, h, dedupe):
    out = []
    for t in texts:
        ids = tok.encode(t, add_special_tokens=False)
        r = kgw.detect_ids(ids, len(tok), h=h, dedupe=dedupe)
        if r["n"] >= 20:
            out.append(r["z"])
    return out


for task in ("humaneval", "mbpp"):
    probs, _ = evalgen.load_task(task)
    gens = [g for gs in cache[task]["gens"] for g in gs]
    human = [p["canonical"] for p in probs]
    for h in (1, 2):
        for dd in (False, True):
            for name, texts in (("model", gens), ("human", human)):
                z = zs(texts, h, dd)
                fpr = sum(x > 4 for x in z) / len(z)
                print(f"{task:9s} h={h} dedupe={int(dd)} {name:5s} n={len(z):5d} mean z={st.mean(z):+.2f} sd={st.pstdev(z):.2f} frac z>4={fpr:.3f}", flush=True)
