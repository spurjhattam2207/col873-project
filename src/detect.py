"""Detector CLI: score a code file for a green/red watermark and print z and a one-sided p-value.

    python -m src.detect --method kgw-norm file.py
    python -m src.detect --method kgw --key 15485863 file.py --floor 20

Scores the first function body (signature and docstring dropped) when the file parses, otherwise the whole text;
--whole scores the whole file, which is what you want for a module with many functions.
z is 0 and the verdict is "too short" when fewer than --floor distinct pairs are scored.
kgw-norm needs only the tokenizer and the key; there is no model.
"""
import argparse
import ast
import math

TOKENIZER = "infly/OpenCoder-1.5B-Instruct"
VOCAB = 96640  # hash domain used for the KGW cells (OpenCoder output size is larger than its tokenizer)


def body_of(text):
    """Entry function body without docstring, or the whole text if it does not parse to a function."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return text
    defs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if not defs:
        return text
    fn = min(defs, key=lambda d: d.lineno)
    body = fn.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]
    if not body:
        return text
    return "\n".join(text.split("\n")[body[0].lineno - 1:body[-1].end_lineno])


def pvalue(z):
    return 0.5 * math.erfc(z / math.sqrt(2))


def score(text, method, key, variant="struct", tok=None, whole=False):
    from transformers import AutoTokenizer
    tok = tok or AutoTokenizer.from_pretrained(TOKENIZER, trust_remote_code=True)
    ids = tok.encode(text if whole else body_of(text), add_special_tokens=False)
    if method == "kgw":
        from src import kgw
        r = kgw.detect_ids(ids, VOCAB, h=1, key=key, dedupe=True)
        return r["z"], r["n"]
    from src import norm
    r = norm.detect_norm(norm.NormVocab(tok), ids, h=1, key=key, variant=variant)
    return (r["z"] if r["n"] else 0.0), r["n"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--method", choices=["kgw", "kgw-norm"], default="kgw-norm")
    ap.add_argument("--variant", choices=["struct", "all"], default="struct", help="kgw-norm: score structural tokens or all")
    ap.add_argument("--key", type=int, default=15485863)
    ap.add_argument("--floor", type=int, default=20, help="minimum distinct pairs for a non-zero z")
    ap.add_argument("--whole", action="store_true", help="score the whole file (a module with many functions), not only the first function")
    a = ap.parse_args(argv)
    z, n = score(open(a.file).read(), a.method, a.key, a.variant, whole=a.whole)
    if n < a.floor:
        print(f"scored pairs: {n} (under the floor of {a.floor}): too short to call, z = 0")
        return
    print(f"scored pairs: {n}  z = {z:.2f}  p = {pvalue(z):.2g}  ({'likely watermarked' if z > 4 else 'no evidence'} at z > 4)")


if __name__ == "__main__":
    main()
