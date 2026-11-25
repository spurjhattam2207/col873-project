"""Attack suite on cached generations: edit the whole program, then score the entry function's body.

Scoring convention: completion-only. After an attack the prompt is gone as a
separate piece, so we parse the attacked program, take the entry function,
drop its signature and docstring and score the body text. Samples that no
longer parse, or have under 20 scored tokens, get z = 0 (undetectable).

usage: python scripts/attack_eval.py --source kgw_2.0 --out results/raw/attack_he_kgw_2.0.json
"""
import argparse
import ast
import json
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, ".")
from src import evalgen, kgw, transforms as T

import os
V = int(os.environ.get("WM_VOCAB", 96640))  # hash domain used by the KGW sweep (151936 for Qwen)
TOKENIZER = os.environ.get("TOKENIZER", "infly/OpenCoder-1.5B-Instruct")
MIN_TOK = 20
ATTACKS = ["identity", "black", "ruff", "strip", "rename", "combo"]


def attack(name, src):
    f = T.ALL
    if name == "identity":
        return src
    if name == "combo":
        return f["black"](f["rename"](f["strip"](src)))
    return f[name](src)


def body_text(src, entry=None):
    """Body of the entry function (first def if entry is missing), minus docstring. None if unparsable."""
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return None
    defs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if not defs:
        return None
    fn = next((d for d in defs if d.name == entry), None) or min(defs, key=lambda d: d.lineno)
    body = fn.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]
    if not body or (len(body) == 1 and isinstance(body[0], ast.Pass)):
        return None  # empty completion; strip turns a docstring-only body into pass
    lines = src.split("\n")
    return "\n".join(lines[body[0].lineno - 1:body[-1].end_lineno])


def make_detector(spec, tok):
    """spec: kgw | head:CKPT | keyed:CKPT:M:THR. Returns text -> (z, scored positions); under MIN_TOK gives z = 0."""
    kind, *args = spec.split(":")
    if kind == "norm":  # norm:VARIANT, model-free
        from src import norm
        vocab = norm.NormVocab(tok)

        def f(text):
            r = norm.detect_norm(vocab, tok.encode(text, add_special_tokens=False), variant=args[0], h=int(args[1]) if len(args) > 1 else 1)
            return r["z"] if r["n"] else 0.0, r["n"]
    elif kind == "kgw":
        def f(text):
            r = kgw.detect_ids(tok.encode(text, add_special_tokens=False), V, h=1, dedupe=True)
            return r["z"], r["n"]
    else:
        import torch
        from src import head as H, headwm, keyed
        sd = torch.load(args[0], map_location="cpu")
        sd = sd.get("head", sd)
        head = H.Head(sd["wte.weight"].shape[0], 2)
        head.load_state_dict(sd)
        head.eval()
        if kind == "bnorm":  # bnorm:CKPT:M:THR:VARIANT
            from src import norm
            vocab = norm.NormVocab(tok)

            def f(text):
                r = keyed.detect_keyed_norm(head, vocab, tok.encode(text, add_special_tokens=False), m=int(args[1]),
                                            thr=float(args[2]), variant=args[3])
                return r["z"], r["T"]
        elif kind == "head":
            def f(text):
                r = headwm.detect(head, tok.encode(text, add_special_tokens=False), 0.5, 0.5)
                return r["z"], r["T"]
        else:
            def f(text):
                r = keyed.detect_keyed(head, tok.encode(text, add_special_tokens=False), m=int(args[1]),
                                       thr=float(args[2]), dedupe=True)
                return r["z"], r["T"]
    return lambda text: (lambda zn: (zn[0] if zn[1] >= MIN_TOK else 0.0, zn[1]))(f(text))


def program(task, prob, comp):
    """The unit a user would edit: prompt plus completion for HumanEval, the code for MBPP."""
    return evalgen.code_only(task, prob, comp)


def run_tests(task, prob, src):
    if task == "humaneval":
        full = src + "\n\n" + prob["test"] + f"\ncheck({prob['entry']})\n"
    else:
        full = prob.get("setup", "") + "\n" + src + "\n\n" + prob["test"] + "\n"
    return evalgen.run_one(full)


def eval_texts(task, probs, comps, det, workers=4):
    """comps[i] is a list of completions. Returns {attack: [[(z, n, parsed, passed)...]...]}."""
    jobs = [(i, j) for i in range(len(probs)) for j in range(len(comps[i]))]

    def one(ij):
        i, j = ij
        prob = probs[i]
        src = program(task, prob, comps[i][j])
        out = {}
        for a in ATTACKS:
            s = attack(a, src)
            b = body_text(s, prob["entry"])
            z, n = det(b) if b is not None else (0.0, 0)
            out[a] = dict(z=z, n=n, parsed=b is not None, passed=run_tests(task, prob, s), body=b)
        return out

    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, jobs))
    table = {a: [[None] * len(c) for c in comps] for a in ATTACKS}
    for (i, j), r in zip(jobs, res):
        for a in ATTACKS:
            table[a][i][j] = r[a]
    return table


RL = {"rl1": "results/raw/head_eval/head_eval.json", "rl2": "results/raw/head_eval_contrast/head_eval.json"}


def load_source(task, probs, src):
    """Returns (completions per problem, stored z or None). Matched sizes: n=2 per problem, B cells are n=1."""
    n = len(probs)
    if src == "human":
        # the prompt is stripped, so a HumanEval body needs the newline the model would have produced
        return [["\n" + p["canonical"] if task == "humaneval" else p["canonical"]] for p in probs], None
    if src == "base":
        return [g[:2] for g in json.load(open("results/raw/opencoder_base_n5.json"))[task]["gens"][:n]], None
    if src in RL:
        return [g[:2] for g in json.load(open(RL[src]))[task]["gens"][:n]], None
    kind, name = src.split("_", 1)
    if kind == "k7b":  # Qwen base, HumanEval, first two samples per problem
        return [c[:2] for c in json.load(open("results/raw/k7b/k7b_humaneval.json"))[name]["gens"][:n]], None
    if kind in ("k1", "k1b"):  # K1 cell, first two samples per problem like the older runs
        for g in (0, 1):
            d = json.load(open(f"results/raw/{kind}/{kind}_{g}.json"))
            if name in d:
                return [c[:2] for c in d[name]["gens"][:n]], None
        raise KeyError(name)
    if kind == "kgw":
        d = json.load(open("results/raw/wllm_humaneval.json"))["dump"][name]
        return d["gens"][:n], d["z"]
    f = {"keyed": "keyed_sweep/keyed_sweep.json", "ablate": "keyed_ablate/keyed_ablate.json"}[kind]
    return json.load(open("results/raw/" + f))[name]["gens"][:n], None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="humaneval")
    ap.add_argument("--source", required=True, help="human | base | rl1 | rl2 | kgw_<delta> | keyed_<cell> | ablate_<cell>")
    ap.add_argument("--detector", default="kgw")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER, trust_remote_code=True)
    probs, _ = evalgen.load_task(a.task, a.limit)
    comps, stored = load_source(a.task, probs, a.source)
    table = eval_texts(a.task, probs, comps, make_detector(a.detector, tok))
    json.dump(dict(task=a.task, source=a.source, detector=a.detector, ids=[p["id"] for p in probs], comps=comps,
                   stored_z=stored, attacks=table,
                   convention="completion-only body of entry function, h=1 dedupe, <20 tokens -> z=0"),
              open(a.out, "w"))
    for atk in ATTACKS:
        flat = [x for r in table[atk] for x in r]
        print(f"{atk:9s} parsed {sum(x['parsed'] for x in flat) / len(flat):.3f} "
              f"pass {sum(x['passed'] for x in flat) / len(flat):.3f} "
              f"mean z {sum(x['z'] for x in flat) / len(flat):+.2f}", flush=True)


if __name__ == "__main__":
    main()
