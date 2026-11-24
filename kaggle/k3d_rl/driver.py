"""GRPO for the watermark head on MBPP-train. Modes:
  ct : CodeTracer-style (the head chooses green), run-2 contrastive reward. Used for the budget test (longer run).
  A  : B-norm policy (head picks where and candidates, keyed norm rule picks green), reward = pass + attack-aware z term.
  C  : as A with the test-based pass term replaced by a static ladder (parse, ruff F-class errors).
Both GPUs of a T4x2 session run one job each. head_sft.pt is the SFT head from the earlier kernel.
Env for local smoke runs: RL_DEVICE=cpu RL_SMOKE=1 RL_HEAD=results/raw/head_sft.pt RL_MODE=A
"""
import glob
import json
import os
import random
import subprocess
import sys
import time

SMOKE = os.environ.get("RL_SMOKE") == "1"
# (mode, steps, seconds cap, optional seed): GPU 0 = budget test, GPU 1 = idea A in the first session
JOBS = json.loads(os.environ.get("RL_JOBS", '[["A", 250, 23400, 3], ["A", 250, 23400, 4]]'))
P_PER_STEP, G, G_REF, MAX_NEW = (1, 2, 2, 40) if SMOKE else (4, 8, 4, 384)
GAMMA, DELTA, THR, M, KEY = 0.5, 2.0, 0.5, 64, 15485863
LR = 5e-5
OUT = os.environ.get("RL_OUT", "/kaggle/working")
ATTACKS = ["black", "rename", "strip", "combo"]


def find_input(name):
    p = os.environ.get("RL_HEAD") if name == "head_sft.pt" else None
    if p:
        return p
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    return hits[0] if hits else None


def ensure_tools():
    try:
        import black, ruff  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "black", "ruff"], check=False)


def train(mode, steps, cap, seed=1234):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList
    from src import evalgen, head as H, headwm, norm, rl_norm

    ensure_tools()
    dev = torch.device(os.environ.get("RL_DEVICE", "cuda"))
    t_start = time.time()
    model_id = "infly/OpenCoder-1.5B-Instruct"
    probs, stop = evalgen.load_task("mbpp_train")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32 if dev.type == "cpu" else torch.float16,
                                              attn_implementation="sdpa", trust_remote_code=True).to(dev).eval()
    for p_ in lm.parameters():
        p_.requires_grad_(False)
    V = lm.get_output_embeddings().weight.shape[0]
    sd = torch.load(find_input("head_sft.pt"), map_location=dev)
    sd = sd.get("head", sd)
    head = H.Head(sd["wte.weight"].shape[0], 2).to(dev)
    head.load_state_dict(sd)
    head.eval()  # no dropout, so the update pass sees the policy the rollout sampled from
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=0.0)
    vocab = norm.NormVocab(tok)
    cache = rl_norm.GreenCache(vocab, KEY, GAMMA, V, dev)

    def zhead_free(code):
        ids = tok(code, add_special_tokens=False)["input_ids"]
        r = norm.detect_norm(vocab, ids, h=1, gamma=GAMMA, key=KEY, variant="all")
        return r["z"] if r["n"] >= 5 else 0.0

    rng = random.Random(seed)
    order = []
    tag = mode if seed == 1234 else f"{mode}_s{seed}"
    log = open(f"{OUT}/grpo_{tag}.jsonl", "a")
    pad_id = tok.pad_token_id
    for step in range(steps):
        if time.time() - t_start > cap:
            print("time limit, stopping at step", step, flush=True)
            break
        ts = time.time()
        if len(order) < P_PER_STEP:
            order = list(range(len(probs)))
            rng.shuffle(order)
        pick = [order.pop() for _ in range(P_PER_STEP)]
        enc = tok([probs[i]["prompt"] for i in pick], return_tensors="pt", padding=True).to(dev)
        Lp_pad = enc["input_ids"].shape[1]
        seeds = [rng.randrange(10**9) for _ in range(len(pick) * G)]
        if mode == "ct":
            proc = headwm.HeadProcessor(head, GAMMA, DELTA, THR, noise_seeds=seeds, prompt_len=Lp_pad)
        else:
            proc = rl_norm.NormHeadProcessor(head, vocab, cache, Lp_pad, M, DELTA, THR, 1, noise_seeds=seeds)
        with torch.no_grad():
            g = lm.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=MAX_NEW,
                            num_return_sequences=G, stop_strings=stop, tokenizer=tok, pad_token_id=pad_id,
                            logits_processor=LogitsProcessorList([proc]))
        gen = g[:, Lp_pad:]
        with torch.no_grad():
            gr = lm.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=MAX_NEW,
                             num_return_sequences=G_REF, stop_strings=stop, tokenizer=tok,
                             pad_token_id=pad_id)[:, Lp_pad:]
        zref = []
        for pi in range(len(pick)):
            zs_ = []
            for r in range(pi * G_REF, (pi + 1) * G_REF):
                n_ = int((gr[r] != pad_id).sum())
                c_ = evalgen.cut_at_stop(tok.decode(gr[r][:n_], skip_special_tokens=True), stop)
                if evalgen.parses(c_):
                    if mode == "ct":
                        zs_.append(headwm.detect(head, tok(c_, add_special_tokens=False)["input_ids"], GAMMA, THR)["z"])
                    else:
                        zs_.append(zhead_free(c_))
                else:
                    zs_.append(0.0)
            zref.append(sum(zs_) / len(zs_))
        del gr
        t_gen = time.time() - ts

        rows = []
        for r in range(gen.shape[0]):
            pi = r // G
            n = int((gen[r] != pad_id).sum())
            comp = evalgen.cut_at_stop(tok.decode(gen[r][:n], skip_special_tokens=True), stop)
            pr = evalgen.parses(comp)
            ok = pr and bool(comp.strip()) and evalgen.run_one(evalgen.full_program("mbpp", probs[pick[pi]], comp))
            if mode == "ct":
                dz = headwm.detect(head, tok(comp, add_special_tokens=False)["input_ids"], GAMMA, THR) if pr else dict(z=0.0, T=0)
                z_clean = z_att = dz["z"]
                T_ = dz["T"]
                ex = dz["z"] - zref[pi]
                zterm = min(max(ex / 4.0, -1.0), 1.0)
                pass_term = float(ok)
            else:
                z_clean = zhead_free(comp) if pr else 0.0
                atk = rng.choice(ATTACKS)
                z_att = zhead_free(rl_norm.attack(atk, comp)) if pr else 0.0
                T_ = 0
                ex = z_att - zref[pi]
                zterm = min(max(ex / 4.0, -1.0), 1.0)
                pass_term = float(ok) if mode == "A" else (rl_norm.static_score(comp) if comp.strip() else 0.0)
            rows.append(dict(n=n, ok=bool(ok), parses=pr, z=z_clean, z_att=z_att, T=T_, zex=ex,
                             reward=pass_term + (zterm if pr else 0.0)))
        rew = [x["reward"] for x in rows]
        adv = headwm.group_advantages(rew, G).to(dev)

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
            if mode == "ct":
                lp = headwm.biased_logprobs(lg, head, full, GAMMA, DELTA, THR, temp=1.0, noise=True, seed=seeds[r], start=Lp - 1)
            else:
                lp = rl_norm.biased_logprobs_norm(lg, head, full, vocab, cache, Lp, M, DELTA, THR, 1, 1.0, seeds[r])
            loss = -(adv[r] * lp.mean()) / len(rows)
            loss.backward()
            used += 1
            del lg, lp, loss
        gn = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)) if used else 0.0
        if used:
            opt.step()
        rec = dict(step=step + 1, mode=mode, reward=sum(rew) / len(rew), pass_=sum(x["ok"] for x in rows) / len(rows),
                   parses=sum(x["parses"] for x in rows) / len(rows), z=sum(x["z"] for x in rows) / len(rows),
                   z_att=sum(x["z_att"] for x in rows) / len(rows), z_ref=sum(zref) / len(zref),
                   z_excess=sum(x["zex"] for x in rows) / len(rows), len=sum(x["n"] for x in rows) / len(rows),
                   adv_used=used, grad_norm=gn, t_gen=round(t_gen), t_upd=round(time.time() - t_upd))
        print("grpo", json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if (step + 1) % 100 == 0 or step + 1 == steps or SMOKE:
            torch.save(head.state_dict(), f"{OUT}/{tag}_head_{step + 1}.pt")
    print("done", tag, "wall", round(time.time() - t_start), "s", flush=True)


if len(sys.argv) > 1 and sys.argv[1] == "job":
    mode, steps, cap, *extra = JOBS[int(sys.argv[2])]
    train(mode, 3 if SMOKE else steps, cap, *extra)
else:
    ps = [subprocess.Popen([sys.executable, __file__, "job", str(i)], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)})
          for i in range(len(JOBS))]
    print("exit codes", [p.wait() for p in ps])
