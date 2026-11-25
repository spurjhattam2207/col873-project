"""Quality-aware best-of-5 on Qwen2.5-Coder-1.5B base (HumanEval, K7b samples, KGW delta 2 and 3), floor 5.

Computes each completion's mean token log-probability under the unbiased Qwen model (Apple GPU), then compares selection
strategies among all five samples per problem: unselected pool, robust pick, quality (more likely half) + robust, log-prob only.
usage: python scripts/qwen_quality.py > results/qwen_quality.md
"""
import json
import os
import sys

import numpy as np
import torch

os.environ["TOKENIZER"] = "Qwen/Qwen2.5-Coder-1.5B"
os.environ["WM_VOCAB"] = "151936"
sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import attack_eval as A
from attack_report import auroc
from src import evalgen
from transformers import AutoModelForCausalLM, AutoTokenizer

FLOOR = 5
A.MIN_TOK = 0
dev = "mps" if torch.backends.mps.is_available() else "cpu"
M = "Qwen/Qwen2.5-Coder-1.5B"
tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
lm = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float16 if dev == "mps" else torch.float32, trust_remote_code=True).to(dev).eval()
det = A.make_detector("kgw", tok)
probs, _ = evalgen.load_task("humaneval")
n = len(probs)
cells = json.load(open("results/raw/k7b/k7b_humaneval.json"))
human = json.load(open("results/raw/attack_he_human.json"))


def zf(body):
    if body is None:
        return 0.0
    zz, m = det(body)
    return zz if m >= FLOOR else 0.0


def meanlp(prompt, comp):
    pr = tok(prompt, add_special_tokens=False)["input_ids"]
    c = tok(comp, add_special_tokens=False)["input_ids"]
    if not c:
        return -20.0
    ids = torch.tensor([pr + c]).to(dev)
    with torch.no_grad():
        lg = lm(ids).logits[0, len(pr) - 1:len(pr) - 1 + len(c)].float()
    return float(torch.log_softmax(lg, -1).gather(1, torch.tensor(c).to(dev)[:, None]).squeeze(1).mean())


hz = {a: np.array([zf(r[0]["body"]) for r in human["attacks"][a]]) for a in ("identity", "combo")}
print("# Quality-aware best-of-5 on Qwen2.5-Coder-1.5B base (HumanEval, KGW, floor 5)\n")
print("All five samples per problem. `pool` is the unselected samples; `robust` the highest min(clean z, combined-attack z); `quality+z` keeps "
      "the more likely half (mean token log-probability) and then the robust best; `logprob only` the most likely sample.\n")
print("| cell | strategy | pass@1 | clean | combo |\n| --- | --- | --- | --- | --- |", flush=True)
for name in ("kgw_d2", "kgw_d3"):
    g = cells[name]
    passed = np.array(g["passed"], float)
    S = np.zeros((n, 5, 2))
    lp = np.zeros((n, 5))
    for i, p in enumerate(probs):
        for j in range(5):
            prog = A.program("humaneval", p, g["gens"][i][j])
            S[i, j, 0] = zf(A.body_text(prog, p["entry"]))
            S[i, j, 1] = zf(A.body_text(A.attack("combo", prog), p["entry"]))
            lp[i, j] = meanlp(p["prompt"], g["gens"][i][j])
    ar = np.arange(n)
    r = np.minimum(S[:, :, 0], S[:, :, 1])
    robust = r.argmax(1)
    qual = np.array([np.argsort(-lp[i])[:3][int(np.argmax(r[i, np.argsort(-lp[i])[:3]]))] for i in range(n)])
    lpo = lp.argmax(1)
    rows = [("pool", passed.mean() * 100, auroc(S[:, :, 0].ravel(), np.repeat(hz["identity"], 5)), auroc(S[:, :, 1].ravel(), np.repeat(hz["combo"], 5)))]
    for nm, pk in (("robust", robust), ("quality+z", qual), ("logprob only", lpo)):
        rows.append((nm, passed[ar, pk].mean() * 100, auroc(S[ar, pk, 0], hz["identity"]), auroc(S[ar, pk, 1], hz["combo"])))
    for nm, a_, b_, c_ in rows:
        print(f"| {name} | {nm} | {a_:.1f} | {b_:.3f} | {c_:.3f} |", flush=True)
    # paired bootstrap over problems: quality+z pick minus the unselected pool
    rng = np.random.default_rng(0)
    d = []
    for _ in range(1000):
        ix = rng.integers(0, n, n)
        d.append((100 * (passed[ar, qual][ix].mean() - passed[ix].mean()),
                  auroc(S[ar, qual, 0][ix], hz["identity"][ix]) - auroc(S[ix, :, 0].ravel(), np.repeat(hz["identity"][ix], 5)),
                  auroc(S[ar, qual, 1][ix], hz["combo"][ix]) - auroc(S[ix, :, 1].ravel(), np.repeat(hz["combo"][ix], 5))))
    ci = np.percentile(d, [2.5, 97.5], axis=0)
    mid = [rows[2][1] - rows[0][1], rows[2][2] - rows[0][2], rows[2][3] - rows[0][3]]
    print(f"| {name} | quality+z minus pool (95% CI) | {mid[0]:+.1f} [{ci[0][0]:+.1f}, {ci[1][0]:+.1f}] | "
          f"{mid[1]:+.3f} [{ci[0][1]:+.3f}, {ci[1][1]:+.3f}] | {mid[2]:+.3f} [{ci[0][2]:+.3f}, {ci[1][2]:+.3f}] |", flush=True)
