

# ---- GRPO for the watermark head on MBPP-train (CodeTracer-lite, our own loop; see src/headwm.py) ----
SMOKE = False
STEPS = 8 if SMOKE else 250
P_PER_STEP, G = 4, 8            # prompts per step, rollouts per prompt
MAX_NEW = 384
GAMMA, DELTA, THR = 0.5, 2.0, 0.5
LR = 5e-5
CONTRAST = True                 # reward the z of the watermarked sample over z of unbiased samples
G_REF = 4                       # unbiased rollouts per prompt used as the reference
SFT_EPOCHS = 1 if SMOKE else 9
MAX_SECONDS = 8 * 60 if SMOKE else 4 * 3600
CKPT_EVERY = 4 if SMOKE else 25
OUT = "/kaggle/working"


def find_input(name):
    import glob
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    return hits[0] if hits else None


def kernel_main():
    import random
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList
    t_start = time.time()
    model_id = "infly/OpenCoder-1.5B-Instruct"
    probs, stop = load_task("mbpp_train")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, attn_implementation="sdpa",
                                              trust_remote_code=True).cuda().eval()
    for p_ in lm.parameters():
        p_.requires_grad_(False)
    V = lm.get_output_embeddings().weight.shape[0]

    head = Head(V, 2).cuda()
    ck = find_input("ckpt.pt")
    step0 = 0
    opt = None
    if ck:
        st = torch.load(ck, map_location="cuda")
        head.load_state_dict(st["head"])
        step0 = st["step"]
        print("resumed from", ck, "step", step0, flush=True)
    else:
        d = json.load(open(find_input("sft_data.json")))
        W_, T_, E_ = build_examples(d["recs"], C=2)
        torch.manual_seed(0)
        t0 = time.time()
        train_sft(head, W_, T_, E_, epochs=SFT_EPOCHS, bs=256, lr=2e-4, device="cuda",
                  log=lambda h: print("sft", json.dumps(h), round(time.time() - t0), "s", flush=True))
        torch.save(head.state_dict(), f"{OUT}/head_sft.pt")
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=0.0)
    if ck and "opt" in st:
        opt.load_state_dict(st["opt"])
    head.eval()  # no dropout, so the update pass sees the same policy the rollout sampled from

    rng = random.Random(1234 + step0)
    order = []
    log = open(f"{OUT}/grpo_log.jsonl", "a")
    pad_id = tok.pad_token_id
    for step in range(step0, STEPS):
        if time.time() - t_start > MAX_SECONDS:
            print("time limit, stopping at step", step, flush=True)
            break
        ts = time.time()
        if len(order) < P_PER_STEP:
            order = list(range(len(probs)))
            rng.shuffle(order)
        pick = [order.pop() for _ in range(P_PER_STEP)]
        enc = tok([probs[i]["prompt"] for i in pick], return_tensors="pt", padding=True).to("cuda")
        Lp_pad = enc["input_ids"].shape[1]
        seeds = [rng.randrange(10**9) for _ in range(len(pick) * G)]
        proc = HeadProcessor(head, GAMMA, DELTA, THR, noise_seeds=seeds, prompt_len=Lp_pad)
        with torch.no_grad():
            g = lm.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                            max_new_tokens=MAX_NEW, num_return_sequences=G, stop_strings=stop, tokenizer=tok,
                            pad_token_id=pad_id, logits_processor=LogitsProcessorList([proc]))
        gen = g[:, Lp_pad:]
        zref = [0.0] * len(pick)
        if CONTRAST:
            with torch.no_grad():
                gr = lm.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                                 max_new_tokens=MAX_NEW, num_return_sequences=G_REF, stop_strings=stop,
                                 tokenizer=tok, pad_token_id=pad_id)[:, Lp_pad:]
            for pi in range(len(pick)):
                zs_ = []
                for r in range(pi * G_REF, (pi + 1) * G_REF):
                    n_ = int((gr[r] != pad_id).sum())
                    c_ = cut_at_stop(tok.decode(gr[r][:n_], skip_special_tokens=True), stop)
                    ids_ = tok(c_, add_special_tokens=False)["input_ids"]
                    zs_.append(detect(head, ids_, GAMMA, THR)["z"] if parses(c_) else 0.0)
                zref[pi] = sum(zs_) / len(zs_)
            del gr
        t_gen = time.time() - ts

        rows = []
        for r in range(gen.shape[0]):
            pi = r // G
            n = int((gen[r] != pad_id).sum())
            text = tok.decode(gen[r][:n], skip_special_tokens=True)
            comp = cut_at_stop(text, stop)
            ok = run_one(full_program("mbpp", probs[pick[pi]], comp)) if comp.strip() else False
            pr = parses(comp)
            ids = tok(comp, add_special_tokens=False)["input_ids"]
            dz = detect(head, ids, GAMMA, THR) if pr else dict(z=0.0, T=0, green=0)
            ex = dz["z"] - zref[pi]  # excess over unbiased text from the same prompt
            zterm = min(max(ex / 4.0, -1.0), 1.0) if CONTRAST else min(max(dz["z"] / 4.0, 0.0), 1.0)
            rows.append(dict(n=n, ok=ok, parses=pr, z=dz["z"], T=dz["T"], zex=ex,
                             reward=float(ok) + (zterm if pr else 0.0)))
        rew = [x["reward"] for x in rows]
        adv = group_advantages(rew, G).cuda()

        t_upd = time.time()
        opt.zero_grad()
        used = 0
        for r, x in enumerate(rows):
            if x["n"] == 0 or abs(float(adv[r])) < 1e-6:
                continue
            pi = r // G
            prompt_ids = enc["input_ids"][pi][enc["attention_mask"][pi].bool()]
            full = torch.cat([prompt_ids, gen[r][:x["n"]]])
            Lp = len(prompt_ids)
            with torch.no_grad():
                lg = lm(full[None], use_cache=False).logits[0, Lp - 1:Lp - 1 + x["n"]]
            lp = biased_logprobs(lg, head, full, GAMMA, DELTA, THR, temp=1.0, noise=True, seed=seeds[r], start=Lp - 1)
            loss = -(adv[r] * lp.mean()) / len(rows)
            loss.backward()
            used += 1
            del lg, lp, loss
        gn = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)) if used else 0.0
        if used:
            opt.step()
        rec = dict(step=step + 1, reward=sum(rew) / len(rew), pass_=sum(x["ok"] for x in rows) / len(rows),
                   parses=sum(x["parses"] for x in rows) / len(rows),
                   z=sum(x["z"] for x in rows) / len(rows), z_ref=sum(zref) / len(zref),
                   z_excess=sum(x["zex"] for x in rows) / len(rows), T=sum(x["T"] for x in rows) / len(rows),
                   len=sum(x["n"] for x in rows) / len(rows), adv_used=used, grad_norm=gn,
                   reward_std_in_group=float(torch.as_tensor(rew).view(-1, G).std(1).mean()),
                   t_gen=round(t_gen), t_upd=round(time.time() - t_upd), peak_gib=torch.cuda.max_memory_allocated() / 2**30)
        print("grpo", json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n"); log.flush()
        if (step + 1) % CKPT_EVERY == 0:
            torch.save(dict(head=head.state_dict(), opt=opt.state_dict(), step=step + 1), f"{OUT}/ckpt.pt")
    torch.save(dict(head=head.state_dict(), opt=opt.state_dict(), step=step + 1), f"{OUT}/ckpt.pt")
    print("done, wall", round(time.time() - t_start), "s", flush=True)


kernel_main()
