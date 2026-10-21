

# ---- training text for the head: MBPP-train canonical code + opencoder samples, with LM entropy per token ----
def lm_entropy(model, tok, texts, maxlen=512, bs=8):
    import torch
    recs = []
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for b in range(0, len(order), bs):
        ix = order[b:b + bs]
        enc = tok([texts[i] for i in ix], return_tensors="pt", padding=True, truncation=True,
                  max_length=maxlen, add_special_tokens=True).to("cuda")
        with torch.no_grad():
            lg = model(**enc).logits               # fp16, (B, L, V)
        for r, i in enumerate(ix):
            m = enc["attention_mask"][r].bool()
            ids = enc["input_ids"][r][m].tolist()
            lp = torch.log_softmax(lg[r][m].float(), -1)   # one row at a time, ~200 MB
            e = (-(lp.exp() * lp).sum(-1)).tolist()    # entropy of the distribution that predicts position j+1
            # ent_for_token[j] = entropy of the prediction that produced ids[j]
            recs.append((i, dict(ids=ids, ent=[0.0] + [round(x, 3) for x in e[:-1]])))
        del lg
        torch.cuda.empty_cache()
    recs.sort()
    return [r for _, r in recs]


def kernel_main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_id = "infly/OpenCoder-1.5B-Instruct"
    probs, stop = load_task("mbpp_train")
    gens, perf = generate(model_id, "mbpp_train", probs, stop, 8, 0.8, 384, 8)
    print("generation", json.dumps(perf), flush=True)
    json.dump(dict(ids=[p["id"] for p in probs], gens=[gens[i] for i in range(len(probs))]),
              open("/kaggle/working/mbpp_train_gens.json", "w"))
    texts, src = [], []
    for i, p in enumerate(probs):
        texts.append(p["prompt"] + p["canonical"]); src.append(("canon", i))
        for c in gens[i]:
            if parses(c):
                texts.append(p["prompt"] + c); src.append(("gen", i))
    print("texts", len(texts), flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, attn_implementation="sdpa",
                                              trust_remote_code=True).cuda().eval()
    recs = lm_entropy(lm, tok, texts)
    allent = [e for r in recs for e in r["ent"][1:]]
    print("tokens", len(allent), "mean entropy", sum(allent) / len(allent),
          "frac >= 1.2", sum(e >= 1.2 for e in allent) / len(allent), flush=True)
    json.dump(dict(vocab=lm.get_output_embeddings().weight.shape[0], recs=recs, src=src),
              open("/kaggle/working/sft_data.json", "w"))


kernel_main()
