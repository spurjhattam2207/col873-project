

# ---- base (unwatermarked) eval, opencoder, humaneval + mbpp test, n=5, temp 0.2 ----
def kernel_main():
    import torch
    model = "infly/OpenCoder-1.5B-Instruct"
    out = {}
    for task, mx in [("humaneval", 512), ("mbpp", 384)]:
        probs, stop = load_task(task)
        gens, perf = generate(model, task, probs, stop, 5, 0.2, mx, 8)
        comps = [gens[i] for i in range(len(probs))]
        res, syn = score(task, probs, comps)
        s = summarize(res, syn)
        print(json.dumps(dict(model=model, task=task, **s, **perf)), flush=True)
        out[task] = dict(summary=s, perf=perf, ids=[p["id"] for p in probs], gens=comps, passed=res, syntax_err=syn)
        torch.cuda.empty_cache()
        json.dump(out, open("/kaggle/working/opencoder_base_n5.json", "w"))


kernel_main()
