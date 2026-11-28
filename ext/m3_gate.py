"""M3 feasibility gate (SemStamp-style): do keyed random-hyperplane sign patterns of UniXcoder embeddings survive paraphrase?

Fixed before computing: embeddings are mean-pooled over tokens and L2-normalised (no centering); b = 16 keyed hyperplanes (standard normal directions
from a seeded generator); (a) = sign-flip rate between pairs of candidates of the same problem, (b) = sign-flip rate between a candidate and its own paraphrase
(prompt A, the paraphrases that exist for 5 candidates per problem of KGW d3 and KGW-norm d3). Proceed only if (b)/(a) < 0.5. Rates are averaged over 20 keys.
Text embedded: the body of the entry function (signature and docstring dropped, as in detection).
usage: python -m ext.m3_gate > results_ext/m3_gate.md
"""
import json

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from ext import common as C

MODEL = "microsoft/unixcoder-base"
B_BITS, KEYS, THR = 16, 20, 0.5


def embed(texts, bs=32):
    tok = AutoTokenizer.from_pretrained(MODEL)
    m = AutoModel.from_pretrained(MODEL).eval()
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            h = m(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        e = (h * mask).sum(1) / mask.sum(1)
        out.append(torch.nn.functional.normalize(e, dim=-1).numpy())
    return np.concatenate(out)


def main():
    probs = C.probs()
    byid = {p["id"]: i for i, p in enumerate(probs)}
    rows = {}
    for r in json.load(open("results/raw/k2c/k2c_paraphrase.json"))["rows"]:
        rows[(r["key"], r["id"])] = r["code"]
    L = ["# M3 gate: semantic-signature stability (UniXcoder, b = 16 hyperplanes)\n",
         "Fixed in advance: proceed only if (b) candidate-vs-own-paraphrase flip rate divided by (a) candidate-vs-candidate (same problem) flip rate is below 0.5. "
         "Embeddings: mean-pooled body of the entry function, L2-normalised, not centered. Rates averaged over 20 random keys; chance level for a bit is 0.5.\n",
         "| cell | (a) candidate vs candidate | (b) candidate vs paraphrase A | ratio (b)/(a) | pairs (a) / (b) | centered variant (a), (b), ratio (not used for the gate) |", "| --- | --- | --- | --- | --- | --- |"]
    ratios = {}
    for cell in ("kgw_d3.0", "knorm_d3.0"):
        gens = C.k1_cell(cell)["gens"]
        cand, para, idx = [], [], []
        for i, p in enumerate(probs):
            for j in range(5):
                sp = C.split_program(p["prompt"] + gens[i][j], p["entry"])
                pc = rows.get((f"{cell}_{j}", p["id"]))
                sq = C.split_program(pc, p["entry"]) if pc else None
                cand.append(sp[1] if sp else None)
                para.append(sq[1] if sq else None)
                idx.append((i, j))
        ok = [k for k in range(len(cand)) if cand[k] and para[k]]  # both parse: (b) uses these; (a) uses parsed candidates
        okc = [k for k in range(len(cand)) if cand[k]]
        Ec = np.zeros((len(cand), 768), np.float32)
        Ep = np.zeros_like(Ec)
        Ec[okc] = embed([cand[k] for k in okc])
        Ep[ok] = embed([para[k] for k in ok])
        mu = Ec[okc].mean(0)
        stats = {}
        for name, cen in (("raw", False), ("centered", True)):
            ra, rb = [], []
            for key in range(KEYS):
                W = np.random.default_rng(1000 + key).standard_normal((768, B_BITS))
                f = lambda E: np.sign((E - (mu if cen else 0)) @ W)
                Sc, Sp = f(Ec), f(Ep)
                fa, fb = [], []
                for i in range(len(probs)):
                    ks = [k for k in okc if idx[k][0] == i]
                    fa += [(Sc[a] != Sc[b]).mean() for x, a in enumerate(ks) for b in ks[x + 1:]]
                fb = [(Sc[k] != Sp[k]).mean() for k in ok]
                ra.append(np.mean(fa))
                rb.append(np.mean(fb))
            stats[name] = (np.mean(ra), np.mean(rb), len(fa), len(fb))
        a, b = stats["raw"][0], stats["raw"][1]
        ratios[cell] = b / a
        c = stats["centered"]
        L.append(f"| {cell} | {a:.3f} | {b:.3f} | {b / a:.2f} | {stats['raw'][2]} / {stats['raw'][3]} | {c[0]:.3f}, {c[1]:.3f}, {c[1] / c[0]:.2f} |")
    passed = all(r < THR for r in ratios.values())
    L.append(f"\nGate ({'PASSED' if passed else 'FAILED'}): ratio threshold {THR}; ratios " + ", ".join(f"{k} {v:.2f}" for k, v in ratios.items()) + ".")
    print("\n".join(L))


if __name__ == "__main__":
    main()
