import glob
import json
import subprocess
import sys

MODEL = "infly/OpenCoder-1.5B-Instruct"
LIMIT = 10


def find_input(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    return hits[0] if hits else None


def job(which):
    import torch
    from transformers import AutoTokenizer, LogitsProcessorList
    from src import evalgen, head as H, keyed, norm
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    vocab = norm.NormVocab(tok)
    probs, stop = evalgen.load_task("humaneval", LIMIT)
    # diagnostic: is a green rate near 0.4 a bug or low entropy on structural tokens?
    cfg = {0: dict(delta=10.0, struct=True, variant="struct"), 1: dict(delta=2.0, struct=False, variant="all")}[which]

    def mk(plen):
        return LogitsProcessorList([norm.NormProcessor(vocab, plen, h=1, gamma=0.5, delta=cfg["delta"], struct_only=cfg["struct"])])
    label = f"diag_{which}_" + json.dumps(cfg)
    detect = lambda ids: norm.detect_norm(vocab, ids, h=1, key=15485863, variant=cfg["variant"])
    mk.wants_plen = True
    gens, perf = evalgen.generate(MODEL, "humaneval", probs, stop, 1, 0.2, 512, 5, make_processors=mk)
    comps = [gens[i] for i in range(len(probs))]
    res, syn = evalgen.score("humaneval", probs, comps)
    zs = [detect(tok.encode(c[0], add_special_tokens=False)) for c in comps]
    json.dump(dict(label=label, ids=[p["id"] for p in probs], comps=comps, passed=res, detect=zs, perf=perf,
                   convention="completion text retokenised, h=1 dedupe"),
              open(f"/kaggle/working/smoke_{which}.json", "w"))
    print(label, "pass", res, "detect", zs, perf, flush=True)


if len(sys.argv) > 1 and sys.argv[1] == "job":
    job(int(sys.argv[2]))
else:
    import os
    ps = [subprocess.Popen([sys.executable, __file__, "job", str(g)], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)})
          for g in (0, 1)]
    print("exit codes", [p.wait() for p in ps])
