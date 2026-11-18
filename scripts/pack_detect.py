"""Clean detection on the K4 HumanEvalPack generations (Java, JS): AUROC against human canonical and base code.

Scoring: completion text only (the method body), h=1, dedupe. z = 0 under the floor (20 and 5 reported).
KGW is token-based; KGW-norm uses the pygments lexer of the language.
usage: python scripts/pack_detect.py > results/pack_detect.md
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from attack_report import auroc
from src import kgw, multilang as ML, norm
from transformers import AutoTokenizer

V = 96640
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
rng = np.random.default_rng(0)
B = 1000


def zn_kgw(text):
    r = kgw.detect_ids(tok.encode(text, add_special_tokens=False), V, h=1, dedupe=True)
    return r["z"], r["n"]


def zn_norm(vocab, variant):
    def f(text):
        r = norm.detect_norm(vocab, tok.encode(text, add_special_tokens=False), variant=variant)
        return (r["z"] if r["n"] else 0.0), r["n"]
    return f


def boot_ci(pos, neg, n_prob):
    d = []
    for _ in range(B):
        idx = rng.integers(0, n_prob, n_prob)
        d.append(auroc(np.concatenate([pos[i] for i in idx]), np.concatenate([neg[i] for i in idx])))
    return np.percentile(d, [2.5, 97.5])


print("# HumanEvalPack Java and JS: clean detection\n")
print("Completion-only text, h=1 with dedupe. AUROC of the watermarked cell against human canonical solutions "
      "(and against the unwatermarked base samples); z=0 under the floor. 95% CI by bootstrap over problems "
      f"({B} resamples, seed 0). n=5 samples per problem.\n")
for lang in ("java", "js"):
    d = json.load(open(f"results/raw/k4/k4_{lang}.json"))
    probs, _ = ML.load_pack(lang)
    norm.use_lang(ML.LEXER[lang])
    vocab = norm.NormVocab(tok)
    dets = {"kgw": zn_kgw, "norm:struct": zn_norm(vocab, "struct"), "norm:all": zn_norm(vocab, "all")}
    human = [p["canonical"] for p in probs]
    print(f"## {lang}\n")
    print("| cell | pass@1 | detector | floor | AUROC vs human | AUROC vs base |")
    print("| --- | --- | --- | --- | --- | --- |")
    cache = {}

    def scores(texts_per_problem, det):
        return [[det(t) for t in ts] for ts in texts_per_problem]

    for dn, det in dets.items():
        cache[("human", dn)] = scores([[h] for h in human], det)
        cache[("base", dn)] = scores(d["base"]["gens"], det)
        for cell in ("kgw_d3", "knorm_d3"):
            cache[(cell, dn)] = scores(d[cell]["gens"], det)
    for cell, dn in (("kgw_d3", "kgw"), ("knorm_d3", "norm:struct"), ("knorm_d3", "norm:all"), ("kgw_d3", "norm:struct"),
                     ("knorm_d3", "kgw")):
        p1 = 100 * np.mean([x for r in d[cell]["passed"] for x in r])
        for floor in (20, 5):
            def z(rows):
                return [np.array([zz if n >= floor else 0.0 for zz, n in r]) for r in rows]
            pos, hum, base = z(cache[(cell, dn)]), z(cache[("human", dn)]), z(cache[("base", dn)])
            ah = auroc(np.concatenate(pos), np.concatenate(hum))
            ab = auroc(np.concatenate(pos), np.concatenate(base))
            lo, hi = boot_ci(pos, hum, len(pos))
            print(f"| {cell} | {p1:.1f} | {dn} | {floor} | {ah:.3f} [{lo:.3f}, {hi:.3f}] | {ab:.3f} |")
    print()
