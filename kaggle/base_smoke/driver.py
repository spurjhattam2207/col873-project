

# ---- debug run: why does qwen stop early on humaneval, and what does a bigger batch give ----
def kernel_main():
    import torch
    for model, bs, lim, n in [("Qwen/Qwen2.5-Coder-1.5B-Instruct", 4, 8, 1),
                              ("infly/OpenCoder-1.5B-Instruct", 16, 32, 5)]:
        probs, stop = load_task("humaneval", lim)
        gens, perf = generate(model, "humaneval", probs, stop, n, 0.2, 512, bs)
        comps = [gens[i] for i in range(len(probs))]
        res, syn = score("humaneval", probs, comps)
        print(json.dumps(dict(model=model, bs=bs, n=n, **summarize(res, syn), **perf)), flush=True)
        if "Qwen" in model:
            for i in range(4):
                print("PROMPT_TAIL", repr(probs[i]["prompt"][-80:]), "GEN", repr(comps[i][0][:200]), flush=True)
            from transformers import AutoTokenizer
            t = AutoTokenizer.from_pretrained(model)
            print("eos", t.eos_token, "pad", t.pad_token, "stop first tok ids", t.encode("\n```"), flush=True)
        torch.cuda.empty_cache()


kernel_main()
