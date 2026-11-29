"""Key-permutation test on pooled paraphrased sets (KGW d3: first sample and robust pick, prompt A and held-out prompt B).
For N in (20, 100) and B draws of N distinct problems, each pooled set (union of distinct (prev, token) pairs) is scored under the default key
and 200 random keys; p = (1 + #random keys with z >= default z) / 201. Reports detection at p <= 0.01 for the paraphrased watermarked sets
and the false positive rate for the paraphrased human sets, plus AUROC against the human sets under the random keys.
usage: python -m ext.para_keys > results_ext/para_keys.md
"""
import json

import numpy as np

from ext import common as C, core
from ext.m2_keys import KEY, codes, green, tok

NKEY, B, NS, FLOOR, n = 200, 300, (20, 100), 20, 164


def main():
    probs = C.probs()
    order = {p["id"]: i for i, p in enumerate(probs)}
    A = {}
    for f in ("k2/k2_paraphrase", "k2b/k2b_paraphrase"):
        for r in json.load(open(f"results/raw/{f}.json"))["rows"]:
            if r["key"] in ("human", "kgw_d3.0", "kgw3_robust"):
                i = order[r["id"]]
                sp = C.split_program(r["code"], probs[i]["entry"]) if r["code"] else None
                A.setdefault(r["key"], [None] * n)[i] = codes(tok.encode(sp[1], add_special_tokens=False)) if sp else None
    _, index = core.load()
    texts = {r["h"]: r["body"] for r in C.read_gz("results_ext/raw/texts.jsonl.gz")}
    Bset = {k: [codes(tok.encode(texts[row[0]], add_special_tokens=False)) if row[0] else None for row in index["paraB/" + k]["paraB"]]
            for k in ("human", "kgw_first", "kgw_robust5")}
    sets = {"A": {"human": A["human"], "KGW d3 first sample": A["kgw_d3.0"], "KGW d3 robust pick": A["kgw3_robust"]},
            "B": {"human": Bset["human"], "KGW d3 first sample": Bset["kgw_first"], "KGW d3 robust pick": Bset["kgw_robust5"]}}
    rng = np.random.default_rng(0)
    keys = [KEY] + list(rng.integers(1, 2 ** 31 - 1, NKEY))

    def pooled(cs):
        cs = [c for c in cs if c is not None and len(c)]
        u = np.unique(np.concatenate(cs)) if cs else np.zeros(0, np.int64)
        m = len(u)
        if m < FLOOR:
            return np.zeros(len(keys))
        return np.array([(green(u // 131072, u % 131072, k).sum() - m / 2) / np.sqrt(m / 4) for k in keys])

    print("# Key-permutation test on pooled paraphrased sets (KGW d3, floor 20)\n")
    print(f"{B} draws of N distinct problems; {NKEY} random keys; p = (1 + #keys with z >= default-key z) / {NKEY + 1}. "
          "Prompt A is the paraphrase prompt used in selection experiments, prompt B the held-out one (T = 0.7). The paraphrased human solutions are scored the same way.\n")
    print("| prompt | N | set | detected at p<=0.01 | median p | AUROC vs paraphrased human under random keys | mean default-key z |\n|---|---|---|---|---|---|---|")
    for pr, S in sets.items():
        for N in NS:
            draws = [rng.choice(n, N, replace=False) for _ in range(B)]
            Z = {k: np.array([pooled([v[p] for p in ps]) for ps in draws]) for k, v in S.items()}
            hk = Z["human"][:, 1:].ravel()
            for k, z in Z.items():
                p = (1 + (z[:, 1:] >= z[:, :1]).sum(1)) / (NKEY + 1)
                au = C.auroc(z[:, 0], hk) if k != "human" else float("nan")
                print(f"| {pr} | {N} | {k} | {100 * (p <= 0.01).mean():.1f}% | {np.median(p):.3f} | {au:.3f} | {z[:, 0].mean():+.2f} |", flush=True)


if __name__ == "__main__":
    main()
