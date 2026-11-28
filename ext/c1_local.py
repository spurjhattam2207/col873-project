"""C1 on the Apple GPU (the Kaggle kernel never left the queue): same cells and settings as ext/kaggle/c1/driver.py. usage: WM_DEVICE=mps python -m ext.c1_local"""
import json
import os

os.environ.setdefault("WM_DEVICE", "mps")
from transformers import LogitsProcessorList

from ext import gen
from src import evalgen, kgw

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
probs, stop = evalgen.load_task("humaneval")
for name, delta in [("base", None), ("kgw_d2", 2.0), ("kgw_d3", 3.0)]:
    mk = (lambda v, d=delta: LogitsProcessorList([kgw.KGWProcessor(v, delta=d)])) if delta else None
    path = f"results_ext/raw/c1_{name}.jsonl"
    gen.generate_jsonl(MODEL, probs, stop, 5, 0.2, 512, 4, path,
                       dict(model=MODEL, cell=name, delta=delta, key=15485863, gamma=0.5, h=1, chat=True), make_processors=mk, chat=True)
    by = {r["id"]: r["samples"] for r in map(json.loads, open(path))}
    comps = [by[p["id"]] for p in probs]
    res, syn = evalgen.score("humaneval", probs, comps)
    print(name, json.dumps(evalgen.summarize(res, syn)), flush=True)
    json.dump(dict(passed=res, syntax=syn, ids=[p["id"] for p in probs]), open(f"results_ext/raw/c1_{name}_scores.json", "w"))
