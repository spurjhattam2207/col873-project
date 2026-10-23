

# ---- generate with the trained head's watermark (delta 2, plain top-k) on HumanEval and MBPP-test ----
DELTA = 2.0


def find_input(name):
    import glob
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    return hits[0] if hits else None


def kernel_main():
    import torch
    from transformers import LogitsProcessorList
    st = torch.load(find_input("ckpt.pt"), map_location="cuda")
    sd = st["head"]
    print("head from step", st["step"], flush=True)
    head = Head(sd["wte.weight"].shape[0], 2).cuda()
    head.load_state_dict(sd)
    head.eval()
    del st
    out = {}
    for task, max_new in (("humaneval", 512), ("mbpp", 384)):
        probs, stop = load_task(task)
        gens, perf = generate("infly/OpenCoder-1.5B-Instruct", task, probs, stop, 5, 0.2, max_new, 8,
                              make_processors=lambda: LogitsProcessorList([HeadProcessor(head, 0.5, DELTA, 0.5)]))
        comps = [gens[i] for i in range(len(probs))]
        res, syn = score(task, probs, comps)
        s = summarize(res, syn)
        print(task, json.dumps(s), json.dumps(perf), flush=True)
        out[task] = dict(summary=s, perf=perf, gens=comps, passed=res)
        json.dump(out, open("/kaggle/working/head_eval.json", "w"))


kernel_main()
