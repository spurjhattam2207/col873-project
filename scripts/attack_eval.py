"""Attack suite on cached generations: edit the whole program, then score the entry function's body.

Scoring convention: completion-only. After an attack the prompt is gone as a
separate piece, so we parse the attacked program, take the entry function,
drop its signature and docstring and score the body text. Samples that no
longer parse, or have under 20 scored tokens, get z = 0 (undetectable).

usage: python scripts/attack_eval.py --task humaneval --method kgw2 --out results/raw/attack_kgw2.json
"""
import argparse
import ast
import json
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, ".")
from src import evalgen, kgw, transforms as T

V = 96640  # hash domain used by the KGW sweep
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


def kgw_z(tok, text, h=1):
    ids = tok.encode(text, add_special_tokens=False)
    r = kgw.detect_ids(ids, V, h=h, dedupe=True)
    return (r["z"] if r["n"] >= MIN_TOK else 0.0), r["n"]


def program(task, prob, comp):
    """The unit a user would edit: prompt plus completion for HumanEval, the code for MBPP."""
    return evalgen.code_only(task, prob, comp)


def run_tests(task, prob, src):
    if task == "humaneval":
        full = src + "\n\n" + prob["test"] + f"\ncheck({prob['entry']})\n"
    else:
        full = prob.get("setup", "") + "\n" + src + "\n\n" + prob["test"] + "\n"
    return evalgen.run_one(full)


def eval_texts(task, probs, comps, tok, workers=4):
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
            z, n = kgw_z(tok, b) if b is not None else (0.0, 0)
            out[a] = dict(z=z, n=n, parsed=b is not None, passed=run_tests(task, prob, s))
        return out

    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, jobs))
    table = {a: [[None] * len(c) for c in comps] for a in ATTACKS}
    for (i, j), r in zip(jobs, res):
        for a in ATTACKS:
            table[a][i][j] = r[a]
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="humaneval")
    ap.add_argument("--delta", default="2.0", help="key in wllm_humaneval dump, or 'base' / 'human'")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
    probs, _ = evalgen.load_task(a.task, a.limit)
    n = len(probs)
    if a.delta == "human":
        # the prompt is stripped, so a HumanEval body needs the newline the model would have produced
        comps = [["\n" + p["canonical"] if a.task == "humaneval" else p["canonical"]] for p in probs]
        stored = None
    elif a.delta == "base":
        base = json.load(open("results/raw/opencoder_base_n5.json"))[a.task]
        comps = [g[:2] for g in base["gens"][:n]]  # n=2 to match the KGW sweep
        stored = None
    else:
        d = json.load(open("results/raw/wllm_humaneval.json"))["dump"][a.delta]
        comps = d["gens"][:n]
        stored = d["z"]
    table = eval_texts(a.task, probs, comps, tok)
    json.dump(dict(task=a.task, source=a.delta, ids=[p["id"] for p in probs], comps=comps,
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
