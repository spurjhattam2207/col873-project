import json
import os
import subprocess
import sys

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
N, BS = 5, 4
# one process per GPU; cells split so both finish early
JOBS = {0: [("base", None), ("kgw_d2", 2.0)], 1: [("kgw_d3", 3.0)]}


def job(g):
    from transformers import LogitsProcessorList
    from src import evalgen, kgw
    sys.path.insert(0, "/kaggle/working")
    from ext import gen
    probs, stop = evalgen.load_task("humaneval")
    for name, delta in JOBS[g]:
        mk = (lambda v, d=delta: LogitsProcessorList([kgw.KGWProcessor(v, delta=d)])) if delta else None
        gen.generate_jsonl(MODEL, probs, stop, N, 0.2, 512, BS, f"/kaggle/working/c1_{name}.jsonl",
                           dict(model=MODEL, cell=name, delta=delta, key=15485863, gamma=0.5, h=1, chat=True),
                           make_processors=mk, chat=True)
        rows = [json.loads(l) for l in open(f"/kaggle/working/c1_{name}.jsonl")]
        by = {r["id"]: r["samples"] for r in rows}
        comps = [by[p["id"]] for p in probs]
        res, syn = evalgen.score("humaneval", probs, comps)
        print(name, json.dumps(evalgen.summarize(res, syn)), flush=True)
        json.dump(dict(passed=res, syntax=syn, ids=[p["id"] for p in probs]), open(f"/kaggle/working/c1_{name}_scores.json", "w"))


if len(sys.argv) > 1 and sys.argv[1] == "job":
    job(int(sys.argv[2]))
else:
    ps = [subprocess.Popen([sys.executable, __file__, "job", str(g)], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}) for g in (0, 1)]
    print("exit codes", [p.wait() for p in ps])
