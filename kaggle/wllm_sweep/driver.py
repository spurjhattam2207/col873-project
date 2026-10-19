

# ---- WLLM (green/red, Kirchenbauer) on HumanEval, delta sweep, opencoder ----
# SMOKE flips to a 20 problem, 2 delta run
SMOKE = False


def kernel_main():
    import torch
    from transformers import AutoTokenizer, LogitsProcessorList
    model = "infly/OpenCoder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    probs, stop = load_task("humaneval", 20 if SMOKE else None)
    n = 2
    rows, dump = [], {}
    for delta in ([1.0, 3.0] if SMOKE else [1.0, 2.0, 3.0]):
        def mk(delta=delta):
            return LogitsProcessorList([KGWProcessor(LAST_VOCAB, gamma=0.5, delta=delta, h=1)])
        gens, perf = generate(model, "humaneval", probs, stop, n, 0.2, 512, 8, make_processors=mk)
        comps = [gens[i] for i in range(len(probs))]
        res, syn = score("humaneval", probs, comps)
        s = summarize(res, syn)
        zs = []
        for cs in comps:
            for c in cs:
                ids = tok.encode(c, add_special_tokens=False)
                r = detect_ids(ids, LAST_VOCAB, h=1, dedupe=True)
                zs.append(r["z"] if r["n"] >= 20 else None)
        ok = [z for z in zs if z is not None]
        row = dict(delta=delta, **s, **perf, n_scored=len(ok), mean_z=sum(ok) / max(len(ok), 1),
                   frac_z_gt4=sum(z > 4 for z in ok) / max(len(ok), 1))
        print(json.dumps(row), flush=True)
        rows.append(row)
        dump[str(delta)] = dict(gens=comps, passed=res, z=zs)
        torch.cuda.empty_cache()
        json.dump(dict(rows=rows, dump=dump), open("/kaggle/working/wllm_humaneval.json", "w"))


kernel_main()
