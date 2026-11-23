import json
import os
import subprocess
import sys

MODEL = "infly/OpenCoder-1.5B-Instruct"
BS = 4
# Replication of the K1 comparison under two other keys with the full 10 samples per problem, so best-of-k selection
# can be checked on a second key. GPU 0: KGW-norm d3; GPU 1: KGW d3.
JOBS = {
    0: [(f"knorm_d3.0_key{k}", "knorm", dict(delta=3.0, key=k), 10) for k in (102, 103)],
    1: [(f"kgw_d3.0_key{k}", "kgw", dict(delta=3.0, key=k), 10) for k in (102, 103)],
}


def job(which):
    from transformers import AutoTokenizer, LogitsProcessorList
    import glob
    import torch
    from src import evalgen, head as H, keyed, kgw, norm
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    vocab = norm.NormVocab(tok)
    probs, stop = evalgen.load_task("humaneval")
    head = None
    if any(k in ("b", "bnorm") for _, k, _, _ in JOBS[which]):
        sd = torch.load(glob.glob("/kaggle/input/**/head_sft.pt", recursive=True)[0], map_location="cuda")
        head = H.Head(sd["wte.weight"].shape[0], 2).cuda()
        head.load_state_dict(sd)
        head.eval()
    out_path = f"/kaggle/working/k9_{which}.json"
    out = {}
    for name, kind, p, n in JOBS[which]:
        def mk(plen):
            if kind == "kgw":
                return LogitsProcessorList([kgw.KGWProcessor(evalgen.LAST_VOCAB, delta=p["delta"], key=p["key"])])
            if kind == "b":
                return LogitsProcessorList([keyed.KeyedProcessor(head, m=p["m"], delta=p["delta"], thr=p["thr"])])
            if kind == "bnorm":
                return LogitsProcessorList([keyed.NormKeyedProcessor(head, vocab, plen, m=p["m"], delta=p["delta"], thr=p["thr"])])
            return LogitsProcessorList([norm.NormProcessor(vocab, plen, h=p.get("h", 1), gamma=p.get("gamma", 0.5),
                                                           delta=p["delta"], key=p.get("key", 15485863),
                                                           struct_only=p.get("struct_only", False))])
        mk.wants_plen = True
        gens, perf = evalgen.generate(MODEL, "humaneval", probs, stop, n, 0.2, 512, BS, make_processors=mk)
        comps = [gens[i] for i in range(len(probs))]
        res, syn = evalgen.score("humaneval", probs, comps)
        s = evalgen.summarize(res, syn)
        print(name, json.dumps(s), round(perf["seconds"]), "s", flush=True)
        out[name] = dict(kind=kind, params=p, summary=s, gens=comps, passed=res, syntax=syn, perf=perf, n=n,
                         ids=[pr["id"] for pr in probs])
        json.dump(out, open(out_path, "w"))


if len(sys.argv) > 1 and sys.argv[1] == "job":
    job(int(sys.argv[2]))
else:
    ps = [subprocess.Popen([sys.executable, __file__, "job", str(g)], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)})
          for g in (0, 1)]
    print("exit codes", [p.wait() for p in ps])
