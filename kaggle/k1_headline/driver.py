import glob
import json
import os
import subprocess
import sys

MODEL = "infly/OpenCoder-1.5B-Instruct"
N, BS = 10, 4

# (name, kind, params). GPU 0 and GPU 1 each run their own list, one process per GPU.
JOBS = {
    0: [("base", "base", {})]
       + [(f"kgw_d{d}", "kgw", dict(delta=d)) for d in (1.0, 2.0, 3.0)]
       + [(f"knorm_d{d}", "knorm", dict(delta=d)) for d in (2.0, 3.0, 4.0)],
    1: [(f"sweet_t{t}_d{d}", "sweet", dict(tau=t, delta=d)) for t, d in ((0.9, 2.0), (0.9, 3.0), (0.6, 3.0))]
       + [(f"b_m8_d{d}", "b", dict(m=8, delta=d)) for d in (1.0, 2.0)]
       + [(f"bnorm_m{m}_d{d}", "bnorm", dict(m=m, delta=d)) for m in (64, 1024) for d in (2.0, 3.0)],
}


def find_input(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    return hits[0] if hits else None


def job(which):
    import torch
    from transformers import AutoTokenizer, LogitsProcessorList
    from src import evalgen, head as H, keyed, kgw, norm, sweet
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    vocab = norm.NormVocab(tok)
    probs, stop = evalgen.load_task("humaneval")
    head = None
    if which == 1:
        sd = torch.load(find_input("head_sft.pt"), map_location="cuda")
        head = H.Head(sd["wte.weight"].shape[0], 2).cuda()
        head.load_state_dict(sd)
        head.eval()
    out_path = f"/kaggle/working/k1_{which}.json"
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for name, kind, p in JOBS[which]:
        if name in out:
            continue

        def mk(plen):
            if kind == "base":
                return None
            if kind == "kgw":
                return LogitsProcessorList([kgw.KGWProcessor(evalgen.LAST_VOCAB, delta=p["delta"])])
            if kind == "knorm":
                return LogitsProcessorList([norm.NormProcessor(vocab, plen, delta=p["delta"], struct_only=False)])
            if kind == "sweet":
                return LogitsProcessorList([sweet.SweetProcessor(evalgen.LAST_VOCAB, tau=p["tau"], delta=p["delta"])])
            if kind == "b":
                return LogitsProcessorList([keyed.KeyedProcessor(head, m=p["m"], delta=p["delta"], thr=0.5)])
            return LogitsProcessorList([keyed.NormKeyedProcessor(head, vocab, plen, m=p["m"], delta=p["delta"], thr=0.5)])
        mk.wants_plen = True
        gens, perf = evalgen.generate(MODEL, "humaneval", probs, stop, N, 0.2, 512, BS,
                                      make_processors=mk if kind != "base" else None)
        comps = [gens[i] for i in range(len(probs))]
        res, syn = evalgen.score("humaneval", probs, comps)
        s = evalgen.summarize(res, syn)
        print(name, json.dumps(s), round(perf["seconds"]), "s", flush=True)
        out[name] = dict(kind=kind, params=p, summary=s, gens=comps, passed=res, syntax=syn, perf=perf, n=N,
                         ids=[pr["id"] for pr in probs])
        json.dump(out, open(out_path, "w"))


if len(sys.argv) > 1 and sys.argv[1] == "job":
    job(int(sys.argv[2]))
else:
    ps = [subprocess.Popen([sys.executable, __file__, "job", str(g)], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)})
          for g in (0, 1)]
    print("exit codes", [p.wait() for p in ps])
