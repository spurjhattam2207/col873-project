"""C1: Qwen2.5-Coder-1.5B-Instruct (chat template, assistant prefilled with the prompt). pass@1, syntax errors, clean and combo AUROC at floors 20 and 5,
human FPR, best-of-5 robust and quality+robust picks with paired CIs against the unselected samples. Needs results_ext/raw/c1_*.jsonl and c1_lp.jsonl.
usage: python -m ext.c1_eval > results_ext/c1_qwen_chat.md
"""
import json

import numpy as np
from transformers import AutoTokenizer

from ext import common as C, core, ewd
from src import evalgen

CELLS = ["base", "kgw_d2", "kgw_d3"]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct")
probs = C.probs()
n = 164
idxs = core.boot_idx()


def rec(sp):
    if sp is None:
        return None
    return ewd.kgw_pairs(tok.encode(sp[1], add_special_tokens=False))


def z(pr, floor):
    return 0.0 if pr is None or len(pr) < floor else ewd.z_plain(sum(p[1] for p in pr), len(pr))


def table(prog_of):
    return {a: [[rec(C.split_program(C.attack(a, prog_of(i, j)), probs[i]["entry"])) for j in range(prog_of.k(i))] for i in range(n)] for a in ("identity", "combo")}


class Prog:
    def __init__(self, f): self.f = f
    def __call__(self, i, j): return self.f(i, j)
    def k(self, i): return self.len[i]


def main():
    human = {a: [[rec(C.split_program(C.attack(a, p["prompt"] + "\n" + p["canonical"]), p["entry"]))] for p in probs] for a in ("identity", "combo")}
    LP = {}
    import os
    for l in (open("results_ext/raw/c1_lp.jsonl") if os.path.exists("results_ext/raw/c1_lp.jsonl") else []):
        r = json.loads(l)
        LP.setdefault(r["key"], np.full((n, 5), np.nan))[int(r["id"].split("/")[1]), r["j"]] = r["lp"]
    out = ["# C1: Qwen2.5-Coder-1.5B-Instruct with the chat template (HumanEval, 5 samples per problem, T = 0.2, top-p 0.95, 512 new tokens, KGW gamma 0.5, h = 1, default key)\n",
           "The user turn asks for the function; the assistant turn is prefilled with a python code fence and the problem prompt, so the model continues the body and the report's completion-only scoring applies unchanged. "
           "Output vocabulary of the model: 151936 (the KGW hash is a function of the token id, so the mask covers all 151936 logits). This replaces the base-model Qwen cell flagged in review. "
           "AUROC vs human solutions (attacked alike for combo), 95% CI bootstrap over problems (1000 resamples, seed 0); selection picks among the 5 samples: robust = argmax min(clean z, combo z), quality+robust = top 3 of 5 by unbiased mean token log-prob, then robust.\n"]
    base = {}
    rows = {}
    for c in CELLS:
        by = {r["id"]: r["samples"] for r in map(json.loads, open(f"results_ext/raw/c1_{c}.jsonl"))}
        comps = [by[p["id"]] for p in probs]
        sc = json.load(open(f"results_ext/raw/c1_{c}_scores.json"))
        rows[c] = dict(comps=comps, passed=np.array(sc["passed"], float), syn=np.array(sc["syntax"], float))
    out += ["| cell | pass@1 | syntax error rate |", "| --- | --- | --- |"]
    for c in CELLS:
        out.append(f"| {c} | {100 * rows[c]['passed'].mean():.1f} | {100 * rows[c]['syn'].mean():.1f}% |")
    for floor in (20, 5):
        Hn = {a: np.array([z(r[0], floor) for r in human[a]]) for a in human}
        out += [f"\n## Floor {floor}\n", f"Human FPR at z > 4 (clean human code): {100 * core.human_fpr(Hn['identity']):.1f}%\n",
                "| cell | selection | pass@1 | clean AUROC | combo AUROC | clean minus unselected | combo minus unselected |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for c in CELLS[1:]:
            R = rows[c]
            S = {}
            for a in human:
                S[a] = np.array([[z(rec(C.split_program(C.attack(a, evalgen.code_only("humaneval", probs[i], R["comps"][i][j])), probs[i]["entry"])), floor)
                                  for j in range(5)] for i in range(n)])
            rob = np.minimum(S["identity"], S["combo"])
            picks = {"unselected": None, "robust": rob.argmax(1)}
            if c in LP:
                keep = np.argsort(-LP[c], 1)[:, :3]
                picks["quality+robust"] = np.array([keep[i][rob[i, keep[i]].argmax()] for i in range(n)])
            pos = {}
            for name, p in picks.items():
                pos[name] = {a: [S[a][i] if p is None else S[a][i, p[i]] for i in range(n)] for a in S}
                p1 = 100 * (R["passed"].mean() if p is None else np.mean([R["passed"][i, p[i]] for i in range(n)]))
                r = {a: core.auroc_ci(pos[name][a], Hn[a], idxs) for a in S}
                d = []
                for a in ("identity", "combo"):
                    if p is None:
                        d.append("")
                        continue
                    v = [C.auroc(np.concatenate([np.atleast_1d(pos[name][a][i]) for i in ix]), Hn[a][ix]) - C.auroc(np.concatenate([np.atleast_1d(pos['unselected'][a][i]) for i in ix]), Hn[a][ix]) for ix in idxs]
                    lo, hi = np.percentile(v, [2.5, 97.5])
                    d.append(f"{r[a][0] - core.auroc_ci(pos['unselected'][a], Hn[a], idxs)[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                out.append(f"| {c} | {name} | {p1:.1f} | " + " | ".join(f"{r[a][0]:.3f} [{r[a][1]:.3f}, {r[a][2]:.3f}]" for a in ("identity", "combo")) + f" | {d[0]} | {d[1]} |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
