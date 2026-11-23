"""Generate HumanEval completions (n=2) from the RL heads of K3 and score them by running the tests.

GPU 0: CodeTracer-style heads at 100..500 steps (budget test), deterministic top-k green rule as in run 2.
GPU 1: B-norm heads from idea A at 100, 200, 250 steps, plus the SFT head with the switch off as the baseline.
Detection (head detector, head-free norm detector, attacks) is done afterwards on CPU from the saved text.
"""
import glob
import json
import os
import subprocess
import sys

MODEL = "infly/OpenCoder-1.5B-Instruct"
N, BS = 2, 8
DELTA, THR, M, KEY = 2.0, 0.5, 64, 15485863
JOBS = {
    0: [("ct", s) for s in (100, 200, 300, 400, 500)],
    1: [("A", s) for s in (100, 200, 250)] + [("sft", 0), ("C", 100), ("C", 200), ("C", 250)]
       + [("A_s2", s) for s in (100, 200, 250)],
}


def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    return hits[0] if hits else None


def job(which):
    import torch
    from transformers import AutoTokenizer, LogitsProcessorList
    from src import evalgen, head as H, headwm, norm, rl_norm
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    vocab = norm.NormVocab(tok)
    probs, stop = evalgen.load_task("humaneval")
    out_path = f"/kaggle/working/k5_{which}.json"
    out = {}
    for mode, step in JOBS[which]:
        f = find("head_sft.pt" if mode == "sft" else f"{mode}_head_{step}.pt")
        if f is None:
            print("missing checkpoint", mode, step, flush=True)
            continue
        sd = torch.load(f, map_location="cuda")
        sd = sd.get("head", sd)
        head = H.Head(sd["wte.weight"].shape[0], 2).cuda()
        head.load_state_dict(sd)
        head.eval()
        cache = {}

        def mk(plen):
            if mode == "ct":
                return LogitsProcessorList([headwm.HeadProcessor(head, 0.5, DELTA, THR)])
            if "c" not in cache:
                cache["c"] = rl_norm.GreenCache(vocab, KEY, 0.5, evalgen.LAST_VOCAB, torch.device("cuda"))
            thr = -1.0 if mode == "sft" else THR  # the SFT head's switch fires on about two tokens, so it is turned off
            return LogitsProcessorList([rl_norm.NormHeadProcessor(head, vocab, cache["c"], plen, M, DELTA, thr)])
        mk.wants_plen = True
        gens, perf = evalgen.generate(MODEL, "humaneval", probs, stop, N, 0.2, 512, BS, make_processors=mk)
        comps = [gens[i] for i in range(len(probs))]
        res, syn = evalgen.score("humaneval", probs, comps)
        s = evalgen.summarize(res, syn)
        from src import keyed

        def zhead(text):
            ids = tok.encode(text, add_special_tokens=False)
            if len(ids) < 3:
                return 0.0
            if mode == "ct":
                return headwm.detect(head, ids, 0.5, THR)["z"]
            return keyed.detect_keyed_norm(head, vocab, ids, m=M, thr=-1.0 if mode == "sft" else THR)["z"]
        z_wm = [[zhead(c) for c in cs] for cs in comps]
        z_h = [zhead("\n" + p["canonical"]) for p in probs]  # the head's own detector on human code
        name = f"{mode}_{step}"
        print(name, json.dumps(s), round(perf["seconds"]), "s", flush=True)
        out[name] = dict(mode=mode, step=step, summary=s, gens=comps, passed=res, n=N, ids=[p["id"] for p in probs],
                         z_wm=z_wm, z_human=z_h)
        json.dump(out, open(out_path, "w"))


if len(sys.argv) > 1 and sys.argv[1] == "job":
    job(int(sys.argv[2]))
else:
    ps = [subprocess.Popen([sys.executable, __file__, "job", str(g)], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)})
          for g in (0, 1)]
    print("exit codes", [p.wait() for p in ps])
