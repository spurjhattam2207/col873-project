"""Shared loaders and attack helpers for the extensions. Existing modules are imported read-only; changed copies live here."""
import ast
import gzip
import hashlib
import json
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from src import evalgen, transforms as T  # noqa: E402

KEY = 15485863
CELLS_K1 = ["kgw_d1.0", "kgw_d2.0", "kgw_d3.0", "knorm_d3.0"]
ATTACKS = ["identity", "black", "strip", "rename", "combo"]
_probs = None


def probs():
    global _probs
    if _probs is None:
        _probs, _ = evalgen.load_task("humaneval")
    return _probs


def k1_cell(cell):
    for g in (0, 1):
        d = json.load(open(f"results/raw/k1/k1_{g}.json"))
        if cell in d:
            return d[cell]
    raise KeyError(cell)


def black_inproc(src):
    """Copy of transforms.format_black that calls black's API instead of a subprocess (same default Mode)."""
    import black
    try:
        ast.parse(src)
        return black.format_str(src, mode=black.Mode())
    except Exception:
        return src


def attack(name, src):
    if name == "identity":
        return src
    if name == "black":
        return black_inproc(src)
    if name == "combo":
        return black_inproc(T.rename_locals(T.strip_comments(src)))
    return T.ALL[name](src)


def split_program(src, entry=None):
    """Copy of attack_eval.body_text that also returns the text before the body: (prefix, body) or None."""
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
        return None
    lines = src.split("\n")
    return "\n".join(lines[:body[0].lineno - 1]) + "\n", "\n".join(lines[body[0].lineno - 1:body[-1].end_lineno])


def h_of(prefix, body):
    return hashlib.sha1((prefix + "\x00" + body).encode()).hexdigest()[:16]


def write_gz(path, rows):
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_gz(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]


def auroc(pos, neg):
    """Mann-Whitney AUROC with ties counted half (same as attack_report.auroc)."""
    from scipy.stats import rankdata
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    r = rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
