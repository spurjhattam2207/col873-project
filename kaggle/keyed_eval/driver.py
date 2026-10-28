

# ---- idea B sweep: keyed partition inside the SFT head's top-m, HumanEval n=1 ----
def find_input(name):
    import glob
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    return hits[0] if hits else None


def kernel_main():
    import torch
    from transformers import LogitsProcessorList
    sd = torch.load(find_input("head_sft.pt"), map_location="cuda")
    head = Head(sd["wte.weight"].shape[0], 2).cuda()
    head.load_state_dict(sd)
    head.eval()
    probs, stop = load_task("humaneval")
    out = {}
    # switch ablation: lower threshold, or off (-1: every position is eligible)
    for m, delta, thr in ((8, 2.0, -1.0), (64, 2.0, -1.0), (1024, 2.0, -1.0), (8, 2.0, 0.2), (64, 2.0, 0.2), (64, 3.0, -1.0)):
        if True:
            gens, perf = generate("infly/OpenCoder-1.5B-Instruct", "humaneval", probs, stop, 1, 0.2, 512, 16,
                                  make_processors=lambda: LogitsProcessorList([KeyedProcessor(head, m=m, delta=delta, thr=thr)]))
            comps = [gens[i] for i in range(len(probs))]
            res, syn = score("humaneval", probs, comps)
            s = summarize(res, syn)
            print("m", m, "delta", delta, "thr", thr, json.dumps(s), round(perf["seconds"]), "s", flush=True)
            out[f"m{m}_d{delta}_t{thr}"] = dict(summary=s, gens=comps, passed=res)
            json.dump(out, open("/kaggle/working/keyed_ablate.json", "w"))


kernel_main()
