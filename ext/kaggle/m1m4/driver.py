import json
import os
import subprocess
import sys

sys.path.insert(0, "/kaggle/working")
IN = "/kaggle/input/col873-ext-inputs"


def job(g):
    import gzip
    from ext import fwd
    texts = [json.loads(l) for l in gzip.open(f"{IN}/texts.jsonl.gz", "rt")]
    if g == 0:
        fwd.m1("m1_gen", texts, "/kaggle/working/m1_gen.jsonl")
    else:
        fwd.m1("m1_proxy", texts, "/kaggle/working/m1_proxy.jsonl", bs=32)
        fwd.m4(json.load(open(f"{IN}/m4_items.json")), "/kaggle/working/m4_logprobs.jsonl")


if len(sys.argv) > 1 and sys.argv[1] == "job":
    job(int(sys.argv[2]))
else:
    ps = [subprocess.Popen([sys.executable, __file__, "job", str(g)], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}) for g in (0, 1)]
    print("exit codes", [p.wait() for p in ps])
