"""Generate completions for HumanEval / MBPP and score them by running the tests.

Prompt format and stop words follow bigcode-evaluation-harness, which is also
what CodeTracer's lm_eval copy does, so numbers stay comparable with theirs.
Kept in one file on purpose: the kaggle kernel gets this file pasted into it.
"""
import argparse
import ast
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

HE_STOP = ["\nclass", "\ndef", "\n#", "\n@", "\nprint", "\nif", "\n```", "<file_sep>"]
MBPP_STOP = ["\nclass", "\nassert", '\n"""', "\nprint", "\nif", "\n<|/", "\n```"]


DEVICE = os.environ.get("WM_DEVICE", "cuda")  # cuda on Kaggle; mps or cpu for a local run
LAST_VOCAB = None  # output vocab of the last model loaded, the watermark needs it


def load_task(name, limit=None):
    from datasets import load_dataset
    if name == "humaneval":
        ds = load_dataset("openai/openai_humaneval", split="test")
        probs = [dict(id=d["task_id"], prompt=d["prompt"].strip(), entry=d["entry_point"],
                      test=d["test"], canonical=d["canonical_solution"]) for d in ds]
        stop = HE_STOP
    elif name in ("mbpp", "mbpp_train"):
        split = "test" if name == "mbpp" else "train"
        ds = load_dataset("google-research-datasets/mbpp", "full", split=split)
        probs = []
        for d in ds:
            p = f'"""\n{d["text"]} Your code should satisfy these tests:\n' \
                + "\n".join(d["test_list"]) + '\n"""\n'
            probs.append(dict(id=f"mbpp/{d['task_id']}", prompt=p, entry=None,
                              test="\n".join(d["test_list"]), canonical=d["code"],
                              setup=d.get("test_setup_code", "")))
        stop = MBPP_STOP
    else:
        raise ValueError(name)
    if limit:
        probs = probs[:limit]
    return probs, stop


def cut_at_stop(text, stop):
    i = min([text.find(s) for s in stop if s in text] or [len(text)])
    return text[:i]


def full_program(task, prob, completion):
    """Source text that is run against the tests."""
    if task == "humaneval":
        return prob["prompt"] + completion + "\n\n" + prob["test"] + f"\ncheck({prob['entry']})\n"
    return prob.get("setup", "") + "\n" + completion + "\n\n" + prob["test"] + "\n"


def code_only(task, prob, completion):
    """The part we parse and later watermark-detect: the function, not the prompt text."""
    return prob["prompt"] + completion if task == "humaneval" else completion


def run_one(src, timeout=10):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(src)
        path = f.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, timeout=timeout)
        return p.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        os.unlink(path)


def parses(src):
    try:
        ast.parse(src)
        return True
    except (SyntaxError, ValueError):
        return False


def score(task, probs, comps, workers=4):
    """comps[i] is the list of completions for probs[i]. Returns per-sample pass / syntax flags."""
    jobs = [(i, j) for i in range(len(probs)) for j in range(len(comps[i]))]
    with ThreadPoolExecutor(workers) as ex:
        passed = list(ex.map(lambda ij: run_one(full_program(task, probs[ij[0]], comps[ij[0]][ij[1]])), jobs))
    res = [[None] * len(c) for c in comps]
    syn = [[None] * len(c) for c in comps]
    for (i, j), ok in zip(jobs, passed):
        res[i][j] = ok
        syn[i][j] = not parses(code_only(task, probs[i], comps[i][j]))
    return res, syn


def summarize(res, syn):
    flat = [x for r in res for x in r]
    sflat = [x for r in syn for x in r]
    return dict(n_problems=len(res), n_samples=len(flat),
                pass1=100.0 * sum(flat) / len(flat), syntax_err=100.0 * sum(sflat) / len(sflat))


def _empty_cache():
    import torch
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    elif DEVICE == "mps":
        torch.mps.empty_cache()


def generate(model_id, task, probs, stop, n, temp, max_new, bs, seed=0, shard=None, make_processors=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    global LAST_VOCAB
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, attn_implementation="sdpa", trust_remote_code=True).to(DEVICE).eval()
    LAST_VOCAB = model.get_output_embeddings().weight.shape[0]
    idx = list(range(len(probs)))
    if shard:
        k, m = shard
        idx = idx[k::m]
    idx.sort(key=lambda i: len(probs[i]["prompt"]))
    out = {}
    peak = [0.0]
    new_tokens, t0 = 0, time.time()
    def run_chunk(chunk):
        nonlocal new_tokens
        enc = tok([probs[i]["prompt"] for i in chunk], return_tensors="pt", padding=True).to(DEVICE)
        g = None
        try:
            with torch.no_grad():
                g = model.generate(**enc, do_sample=temp > 0, temperature=temp or None,
                                   top_p=0.95 if temp > 0 else None, max_new_tokens=max_new,
                                   num_return_sequences=n, stop_strings=stop, tokenizer=tok,
                                   pad_token_id=tok.pad_token_id,
                                   logits_processor=(make_processors(enc["input_ids"].shape[1]) if getattr(make_processors, "wants_plen", False)
                                                    else make_processors()) if make_processors else None)
        except torch.OutOfMemoryError:
            pass  # retry below, outside the except block so the traceback lets go of the tensors
        if g is None:
            del enc
            gc.collect()
            _empty_cache()
            if len(chunk) == 1:
                raise RuntimeError(f"OOM on a single problem {probs[chunk[0]]['id']}")
            h = len(chunk) // 2
            run_chunk(chunk[:h])
            run_chunk(chunk[h:])
            return
        gen = g[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        for r, i in enumerate(chunk):
            out[i] = [cut_at_stop(t, stop) for t in texts[r * n:(r + 1) * n]]
        new_tokens += int((gen != tok.pad_token_id).sum())
        peak[0] = max(peak[0], torch.cuda.max_memory_allocated() / 2**30 if DEVICE == "cuda" else 0.0)

    for b in range(0, len(idx), bs):
        run_chunk(idx[b:b + bs])
        if os.environ.get("WM_PROGRESS"):
            print(f"progress {min(b + bs, len(idx))}/{len(idx)} problems, {round(time.time() - t0)} s", flush=True)
    dt = time.time() - t0
    del model
    gc.collect()
    _empty_cache()
    return out, dict(seconds=dt, new_tokens=new_tokens, tok_per_s=new_tokens / max(dt, 1e-9),
                     peak_gib=peak[0])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--temp", type=float, default=0.2)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", default=None, help="k/m")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    probs, stop = load_task(a.task, a.limit)
    shard = tuple(int(x) for x in a.shard.split("/")) if a.shard else None
    gens, perf = generate(a.model, a.task, probs, stop, a.n, a.temp, a.max_new, a.bs, shard=shard)
    json.dump(dict(model=a.model, task=a.task, n=a.n, temp=a.temp, max_new=a.max_new, perf=perf,
                   ids=[probs[i]["id"] for i in sorted(gens)],
                   gens=[gens[i] for i in sorted(gens)], index=sorted(gens)), open(a.out, "w"))
    print("generated", len(gens), "problems", perf, flush=True)


if __name__ == "__main__":
    main()
