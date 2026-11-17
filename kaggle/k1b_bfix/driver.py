import glob
import json
import os
import subprocess
import sys

MODEL = "infly/OpenCoder-1.5B-Instruct"
N, BS = 10, 4

# (name, kind, params). GPU 0 and GPU 1 each run their own list, one process per GPU.
# K1 had the head switch at thr 0.5, which fires on about 2 tokens per sample here, so B was unwatermarked.
# These are the B cells again with the switch off (thr -1: every position eligible, candidates are the head's top-m).
JOBS = {
    0: [("b_m64_d2.0_t-1", "b", dict(m=64, delta=2.0, thr=-1.0)), ("b_m1024_d2.0_t-1", "b", dict(m=1024, delta=2.0, thr=-1.0)),
        ("bnorm_m64_d2.0_t-1", "bnorm", dict(m=64, delta=2.0, thr=-1.0)),
        ("bnorm_m1024_d2.0_t-1", "bnorm", dict(m=1024, delta=2.0, thr=-1.0))],
    1: [("b_m64_d3.0_t-1", "b", dict(m=64, delta=3.0, thr=-1.0)),
        ("bnorm_m64_d3.0_t-1", "bnorm", dict(m=64, delta=3.0, thr=-1.0)),
        ("bnorm_m1024_d3.0_t-1", "bnorm", dict(m=1024, delta=3.0, thr=-1.0))],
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
    if True:
        sd = torch.load(find_input("head_sft.pt"), map_location="cuda")
        head = H.Head(sd["wte.weight"].shape[0], 2).cuda()
        head.load_state_dict(sd)
        head.eval()
    out_path = f"/kaggle/working/k1b_{which}.json"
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
                return LogitsProcessorList([keyed.KeyedProcessor(head, m=p["m"], delta=p["delta"], thr=p["thr"])])
            return LogitsProcessorList([keyed.NormKeyedProcessor(head, vocab, plen, m=p["m"], delta=p["delta"], thr=p["thr"])])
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
