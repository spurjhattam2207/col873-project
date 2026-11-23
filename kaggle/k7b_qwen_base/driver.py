import json
import os
import subprocess
import sys

MODEL = "Qwen/Qwen2.5-Coder-1.5B"
BS = 4
N_OF = {"humaneval": 5, "mbpp": 2}  # MBPP n=2 keeps the norm cells inside the time budget
TASK = {0: "humaneval", 1: "mbpp"}
CELLS = [("base", "base", {}), ("kgw_d2", "kgw", dict(delta=2.0)), ("kgw_d3", "kgw", dict(delta=3.0)),
         ("knorm_d3", "knorm", dict(delta=3.0))]


def job(which):
    from transformers import AutoTokenizer, LogitsProcessorList
    from src import evalgen, kgw, norm
    task = TASK[which]
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    vocab = norm.NormVocab(tok)
    probs, stop = evalgen.load_task(task)
    out_path = f"/kaggle/working/k7b_{task}.json"
    out = {}
    for name, kind, p in CELLS:
        def mk(plen):
            if kind == "kgw":
                return LogitsProcessorList([kgw.KGWProcessor(evalgen.LAST_VOCAB, delta=p["delta"])])
            return LogitsProcessorList([norm.NormProcessor(vocab, plen, delta=p["delta"], struct_only=False)])
        mk.wants_plen = True
        gens, perf = evalgen.generate(MODEL, task, probs, stop, N_OF[task], 0.2, 512, BS,
                                      make_processors=mk if kind != "base" else None)
        comps = [gens[i] for i in range(len(probs))]
        res, syn = evalgen.score(task, probs, comps)
        s = evalgen.summarize(res, syn)
        print(task, name, json.dumps(s), round(perf["seconds"]), "s", "vocab", evalgen.LAST_VOCAB, flush=True)
        out[name] = dict(kind=kind, params=p, summary=s, gens=comps, passed=res, syntax=syn, perf=perf, n=N_OF[task],
                         ids=[pr["id"] for pr in probs], vocab=evalgen.LAST_VOCAB)
        json.dump(out, open(out_path, "w"))


if len(sys.argv) > 1 and sys.argv[1] == "job":
    job(int(sys.argv[2]))
else:
    ps = [subprocess.Popen([sys.executable, __file__, "job", str(g)], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)})
          for g in (0, 1)]
    print("exit codes", [p.wait() for p in ps])
