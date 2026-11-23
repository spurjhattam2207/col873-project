"""Detection (clean and combined attack) for the K8 cells: low deltas, structural-only bias, key variance, h=2, gamma=0.25.

Each cell's samples are attacked once (identity and combo); every relevant detector then scores the same bodies.
Key-variance cells use their own key for both the watermarked samples and the human negatives. AUROC vs human, floors 20
and 5 on distinct scored pairs, first N samples per problem (4 for n=10 cells, all 2 for key cells).
usage: python scripts/k8_detect.py > results/k8_detect.md
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import attack_eval as A
from attack_report import auroc
from src import evalgen, kgw, norm
from transformers import AutoTokenizer

V = 96640
H = "results/raw/head_sft.pt"
tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
vocab = norm.NormVocab(tok)
probs, _ = evalgen.load_task("humaneval")
cells = {}
for g in (0, 1):
    cells.update(json.load(open(f"results/raw/k8/k8_{g}.json")))
human = json.load(open("results/raw/attack_he_human.json"))
A.MIN_TOK = 0  # floors applied below


def nd(variant, key=15485863, h=1, gamma=0.5):
    def f(body):
        r = norm.detect_norm(vocab, tok.encode(body, add_special_tokens=False), h=h, gamma=gamma, key=key, variant=variant)
        return (r["z"] if r["n"] else 0.0), r["n"]
    return f


def kd(key=15485863):
    def f(body):
        r = kgw.detect_ids(tok.encode(body, add_special_tokens=False), V, h=1, key=key, dedupe=True)
        return r["z"], r["n"]
    return f


# cell -> list of (label, detector factory kwargs); key cells carry their key
KEYS = [101, 102, 103, 104, 105]
plan = {}
for c in ("knorm_d1.0", "knorm_d1.5"):
    plan[c] = [("struct", nd("struct")), ("all", nd("all"))]
for c in ("knorm_struct_d2.0", "knorm_struct_d3.0", "knorm_struct_d4.0", "knorm_struct_d6.0"):
    plan[c] = [("struct", nd("struct")), ("all", nd("all"))]
plan["knorm_h2_d3.0"] = [("struct h=2", nd("struct", h=2)), ("all h=2", nd("all", h=2))]
plan["knorm_g25_d3.0"] = [("struct g=.25", nd("struct", gamma=0.25)), ("all g=.25", nd("all", gamma=0.25))]
plan["b_m64_d1.0_t-1"] = [("keyed m64", A.make_detector(f"keyed:{H}:64:-1.0", tok))]
plan["bnorm_m64_d1.0_t-1"] = [("bnorm m64 struct", A.make_detector(f"bnorm:{H}:64:-1.0:struct", tok))]
for k in KEYS:
    plan[f"knorm_d3.0_key{k}"] = [("struct", nd("struct", key=k)), ("all", nd("all", key=k))]
    plan[f"kgw_d3.0_key{k}"] = [("kgw", kd(k))]


def bodies(cell, nsamp):
    out = {}
    for atk in ("identity", "combo"):
        out[atk] = []
        for i, p in enumerate(probs):
            row = []
            for c in cells[cell]["gens"][i][:nsamp]:
                row.append(A.body_text(A.attack(atk, A.program("humaneval", p, c)), p["entry"]))
            out[atk].append(row)
    return out


def zs(bs, det, floor):
    return [np.array([(lambda zn: zn[0] if zn[1] >= floor else 0.0)(det(b)) if b else 0.0 for b in row]) for row in bs]


human_b = {atk: [[row[0]["body"]] for row in human["attacks"][atk]] for atk in ("identity", "combo")}
rows, keyed = [], {}
for cell, dets in plan.items():
    nsamp = 2 if "_key" in cell else 4
    bs = bodies(cell, nsamp)
    p1 = cells[cell]["summary"]["pass1"]
    for label, det in dets:
        if "_key" in cell:
            key = int(cell.rsplit("key", 1)[1])
            det_h = nd(label, key=key) if label in ("struct", "all") else kd(key)
        else:
            det_h = det
        res = {}
        for floor in (20, 5):
            for atk in ("identity", "combo"):
                pos = np.concatenate(zs(bs[atk], det, floor))
                neg = np.concatenate(zs(human_b[atk], det_h, floor))
                res[(floor, atk)] = auroc(pos, neg)
        rows.append((cell, label, p1, res))
        print(f"{cell} {label} done", file=sys.stderr, flush=True)

print("# K8: low deltas, structural-only bias, key variance, h=2 and gamma=0.25 (HumanEval, OpenCoder-1.5B-Instruct)\n")
print("AUROC vs human on clean and combined-attack text; floor = minimum distinct scored pairs; first 4 samples per problem "
      "(first 2 for key cells). pass@1 is over all samples of the cell.\n")
print("| cell | detector | pass@1 | clean f20 | combo f20 | clean f5 | combo f5 |\n| --- | --- | --- | --- | --- | --- | --- |")
for cell, label, p1, r in rows:
    print(f"| {cell} | {label} | {p1:.1f} | {r[(20, 'identity')]:.3f} | {r[(20, 'combo')]:.3f} | {r[(5, 'identity')]:.3f} | {r[(5, 'combo')]:.3f} |")
print("\n## Key variance (5 keys, n=2 samples per problem)\n")
print("| method | pass@1 mean (sd) | clean f5 mean (sd) | combo f5 mean (sd) |\n| --- | --- | --- | --- |")
for fam, label in (("knorm_d3.0_key", "struct"), ("knorm_d3.0_key", "all"), ("kgw_d3.0_key", "kgw")):
    rs = [(p1, r) for cell, lab, p1, r in rows if cell.startswith(fam) and lab == label]
    m = lambda f: f"{np.mean(f):.3f} ({np.std(f):.3f})"
    print(f"| {fam.split('_key')[0]} {label} | {np.mean([x[0] for x in rs]):.1f} ({np.std([x[0] for x in rs]):.1f}) | "
          f"{m([x[1][(5, 'identity')] for x in rs])} | {m([x[1][(5, 'combo')] for x in rs])} |")
