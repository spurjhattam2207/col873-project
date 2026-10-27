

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
    for m in (2, 4, 8, 16):
        for delta in (1.0, 2.0, 3.0):
            gens, perf = generate("infly/OpenCoder-1.5B-Instruct", "humaneval", probs, stop, 1, 0.2, 512, 16,
                                  make_processors=lambda: LogitsProcessorList([KeyedProcessor(head, m=m, delta=delta)]))
            comps = [gens[i] for i in range(len(probs))]
            res, syn = score("humaneval", probs, comps)
            s = summarize(res, syn)
            print("m", m, "delta", delta, json.dumps(s), round(perf["seconds"]), "s", flush=True)
            out[f"m{m}_d{delta}"] = dict(summary=s, gens=comps, passed=res)
            json.dump(out, open("/kaggle/working/keyed_sweep.json", "w"))


kernel_main()
