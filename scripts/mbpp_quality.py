"""Quality-aware best-of-6 on MBPP-test (OpenCoder-1.5B-Instruct, KGW, floor 5, local six-sample cells).

Same strategies as scripts/qwen_quality.py: pool, robust pick, quality (more likely half by mean token log-prob) + robust, log-prob only.
Log-probs are computed on the Apple GPU over prompt + sample. usage: python scripts/mbpp_quality.py > results/mbpp_quality.md
"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import attack_eval as A
from attack_report import auroc
from src import evalgen
from transformers import AutoModelForCausalLM, AutoTokenizer

FLOOR = 5
A.MIN_TOK = 0
dev = "mps" if torch.backends.mps.is_available() else "cpu"
M = "infly/OpenCoder-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
lm = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float16 if dev == "mps" else torch.float32, trust_remote_code=True).to(dev).eval()
det = A.make_detector("kgw", tok)
probs, _ = evalgen.load_task("mbpp")
n = len(probs)
cells = {}
for f in ("results/raw/local/mbpp_n6.json", "results/raw/local/mbpp_n6_d2.json"):
    try:
        cells.update(json.load(open(f)))
    except FileNotFoundError:
        pass


def z(code):
    b = A.body_text(code, None) if code else None
    if b is None:
        return 0.0
    zz, m = det(b)
    return zz if m >= FLOOR else 0.0


def meanlp(prompt, comp):
    pr = tok(prompt, add_special_tokens=True)["input_ids"]
    c = tok(comp, add_special_tokens=False)["input_ids"][:512]
    if not c:
        return -20.0
    with torch.no_grad():
        lg = lm(torch.tensor([pr + c]).to(dev)).logits[0, len(pr) - 1:len(pr) - 1 + len(c)].float()
    return float(torch.log_softmax(lg, -1).gather(1, torch.tensor(c).to(dev)[:, None]).squeeze(1).mean())


hz = {"identity": np.array([z(p["canonical"]) for p in probs]), "combo": np.array([z(A.attack("combo", p["canonical"])) for p in probs])}
print("# Quality-aware best-of-6 on MBPP-test (OpenCoder-1.5B-Instruct, KGW, floor 5)\n")
print("All six samples per problem. `quality+z` keeps the three most likely samples (mean token log-probability), then the robust best.\n")
print("| cell | strategy | pass@1 | clean | combo |\n| --- | --- | --- | --- | --- |", flush=True)
for name, g in cells.items():
    passed = np.array(g["passed"], float)
    k = passed.shape[1]
    S = np.array([[[z(c), z(A.attack("combo", c))] for c in g["gens"][i]] for i in range(n)])
    lp = np.array([[meanlp(probs[i]["prompt"], c) for c in g["gens"][i]] for i in range(n)])
    r = np.minimum(S[:, :, 0], S[:, :, 1])
    ar = np.arange(n)
    top = np.argsort(-lp, 1)[:, :k // 2]
    qual = np.array([top[i][int(np.argmax(r[i, top[i]]))] for i in range(n)])
    rows = [("pool", passed.mean() * 100, auroc(S[:, :, 0].ravel(), np.repeat(hz["identity"], k)), auroc(S[:, :, 1].ravel(), np.repeat(hz["combo"], k)))]
    for nm, pk in (("robust", r.argmax(1)), ("quality+z", qual), ("logprob only", lp.argmax(1))):
        rows.append((nm, passed[ar, pk].mean() * 100, auroc(S[ar, pk, 0], hz["identity"]), auroc(S[ar, pk, 1], hz["combo"])))
    for nm, a_, b_, c_ in rows:
        print(f"| {name} | {nm} | {a_:.1f} | {b_:.3f} | {c_:.3f} |", flush=True)
    # paired bootstrap over problems: quality+z pick minus the unselected pool
    rng = np.random.default_rng(0)
    d = []
    for _ in range(1000):
        ix = rng.integers(0, n, n)
        d.append((100 * (passed[ar, qual][ix].mean() - passed[ix].mean()),
                  auroc(S[ar, qual, 0][ix], hz["identity"][ix]) - auroc(S[ix, :, 0].ravel(), np.repeat(hz["identity"][ix], k)),
                  auroc(S[ar, qual, 1][ix], hz["combo"][ix]) - auroc(S[ix, :, 1].ravel(), np.repeat(hz["combo"][ix], k))))
    ci = np.percentile(d, [2.5, 97.5], axis=0)
    mid = [rows[2][1] - rows[0][1], rows[2][2] - rows[0][2], rows[2][3] - rows[0][3]]
    print(f"| {name} | quality+z minus pool (95% CI) | {mid[0]:+.1f} [{ci[0][0]:+.1f}, {ci[1][0]:+.1f}] | "
          f"{mid[1]:+.3f} [{ci[0][1]:+.3f}, {ci[1][1]:+.3f}] | {mid[2]:+.3f} [{ci[0][2]:+.3f}, {ci[1][2]:+.3f}] |", flush=True)
