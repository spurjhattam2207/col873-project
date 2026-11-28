"""Forward-pass jobs (run on Kaggle, fp16, resumable JSONL).

m1_gen   : per text, Shannon entropy and spike entropy of the generator's next-token distribution at every body token,
           without the prompt (context = BOS + body) and with it (context = prefix + body).
m1_proxy : same without prompt under a proxy model of another family, aligned to generator tokens by character offsets.
m4       : mean token log-probability of each completion given its prompt, under the unbiased generator.
Spike entropy: sum_k p_k / (1 + p_k)  (z = 1).
"""
import json
import os
import sys
import time

import torch

GEN = "infly/OpenCoder-1.5B-Instruct"
PROXY = "Salesforce/codegen-350M-mono"
MAXB = 700


def pieces_offsets(tok, ids):
    """Start character of every generator token in the decoded body. SentencePiece style: '▁' is a space."""
    off, c = [], 0
    for t in tok.convert_ids_to_tokens(ids):
        off.append(c)
        c += 1 if (t.startswith("<0x") and t.endswith(">") and len(t) == 6) else len(t.replace("▁", " "))
    return off, c


def load(name, dev):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, trust_remote_code=True).to(dev).eval()
    return tok, m


def ent_se(logits):
    lp = torch.log_softmax(logits.float(), -1)
    p = lp.exp()
    return (-(p * lp).sum(-1)).tolist(), (p / (1 + p)).sum(-1).tolist()


def rnd(x):
    return [round(v, 4) for v in x]


def batches(items, key, bs):
    items = sorted(items, key=key)
    for i in range(0, len(items), bs):
        yield items[i:i + bs]


def run_forward(model, seqs, dev):
    """seqs: list of id lists. Returns logits list (right padded forward, one tensor per sequence, unpadded)."""
    L = max(len(s) for s in seqs)
    ids = torch.zeros(len(seqs), L, dtype=torch.long)
    att = torch.zeros(len(seqs), L, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
    with torch.no_grad():
        out = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits
    return out


def done_ids(path, key="h"):
    return {json.loads(l)[key] for l in open(path)} if os.path.exists(path) else set()


def m1(mode, texts, out, dev="cuda", bs=16):
    done = done_ids(out)
    todo = [t for t in texts if t["h"] not in done]
    print(mode, "todo", len(todo), flush=True)
    gtok, gm = load(GEN, dev) if mode == "m1_gen" else (None, None)
    if mode == "m1_proxy":
        from transformers import AutoTokenizer
        gtok = AutoTokenizer.from_pretrained(GEN, trust_remote_code=True)
        ptok, gm = load(PROXY, dev)
    t0 = time.time()
    with open(out, "a") as f:
        for n, chunk in enumerate(batches(todo, lambda t: len(t["body"]), bs)):
            ids = [gtok.encode(t["body"], add_special_tokens=False)[:MAXB] for t in chunk]
            if mode == "m1_gen":
                res = [dict(h=t["h"]) for t in chunk]
                # no prompt: BOS + body, output k predicts body token k
                lg = run_forward(gm, [[gtok.bos_token_id] + i for i in ids], dev)
                for r, i, l in zip(res, ids, lg):
                    r["H"], r["SE"] = map(rnd, ent_se(l[:len(i)]))
                # with prompt: prefix + body, output at len(pr)-1+k predicts body token k
                prs = [gtok(t["prefix"], add_special_tokens=True)["input_ids"][-400:] for t in chunk]
                lg = run_forward(gm, [p + i for p, i in zip(prs, ids)], dev)
                for r, i, p, l in zip(res, ids, prs, lg):
                    r["Hp"], r["SEp"] = map(rnd, ent_se(l[len(p) - 1:len(p) - 1 + len(i)]))
            else:
                bos = ptok.bos_token_id if ptok.bos_token_id is not None else ptok.eos_token_id
                penc = [ptok(t["body"], return_offsets_mapping=True, add_special_tokens=False) for t in chunk]
                pids = [e["input_ids"][:MAXB] for e in penc]
                lg = run_forward(gm, [[bos] + i for i in pids], dev)
                res = []
                for t, i, e, p, l in zip(chunk, ids, penc, pids, lg):
                    H, SE = ent_se(l[:len(p)])
                    starts = [o[0] for o in e["offset_mapping"][:len(p)]]
                    goff, _ = pieces_offsets(gtok, i)
                    # proxy token covering the start character of each generator token (last proxy token starting at or before it)
                    import bisect
                    j = [max(0, bisect.bisect_right(starts, c) - 1) for c in goff]
                    res.append(dict(h=t["h"], H=rnd([H[k] for k in j]), SE=rnd([SE[k] for k in j])))
            for r in res:
                f.write(json.dumps(r) + "\n")
            f.flush()
            if n % 20 == 0:
                print(mode, n * bs, len(todo), round(time.time() - t0), "s", flush=True)


def m4(items, out, dev="cuda", bs=8):
    """items: {key, id, j, prompt, comp}. Mean token log-prob of comp given prompt."""
    done = {(r["key"], r["id"], r["j"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    todo = [x for x in items if (x["key"], x["id"], x["j"]) not in done]
    tok, m = load(GEN, dev)
    with open(out, "a") as f:
        for chunk in batches(todo, lambda x: len(x["prompt"]) + len(x["comp"]), bs):
            prs = [tok(x["prompt"], add_special_tokens=True)["input_ids"] for x in chunk]
            cs = [tok(x["comp"], add_special_tokens=False)["input_ids"][:512] for x in chunk]
            lg = run_forward(m, [p + c for p, c in zip(prs, cs)], dev)
            for x, p, c, l in zip(chunk, prs, cs, lg):
                if not c:
                    lp = -20.0
                else:
                    ls = torch.log_softmax(l[len(p) - 1:len(p) - 1 + len(c)].float(), -1)
                    lp = float(ls.gather(1, torch.tensor(c, device=ls.device)[:, None]).mean())
                f.write(json.dumps(dict(key=x["key"], id=x["id"], j=x["j"], lp=round(lp, 5))) + "\n")
            f.flush()
