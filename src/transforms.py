"""Semantics-preserving edits used to test watermark robustness.

Each function takes python source and returns python source. If the input
doesn't parse we hand it back untouched, the caller counts that separately.
"""
import ast
import builtins
import io
import subprocess
import sys
import tokenize


def _parses(src):
    try:
        ast.parse(src)
        return True
    except SyntaxError:
        return False


def format_black(src):
    if not _parses(src):
        return src
    p = subprocess.run([sys.executable, "-m", "black", "-q", "-"],
                       input=src, capture_output=True, text=True)
    return p.stdout if p.returncode == 0 else src


def format_ruff(src):
    if not _parses(src):
        return src
    p = subprocess.run([sys.executable, "-m", "ruff", "format", "-q", "-"],
                       input=src, capture_output=True, text=True)
    return p.stdout if p.returncode == 0 else src


def _docstring_nodes(tree):
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            b = node.body
            if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) \
                    and isinstance(b[0].value.value, str):
                out.append((node, b[0]))
    return out


def strip_comments(src, docstrings=True):
    if not _parses(src):
        return src
    lines = src.split("\n")
    drop = set()
    if docstrings:
        tree = ast.parse(src)
        edits = []
        for owner, doc in _docstring_nodes(tree):
            only = len(owner.body) == 1
            edits.append((doc.lineno, doc.end_lineno, only, doc.col_offset))
        # bottom-up so earlier line numbers stay valid
        for start, end, only, col in sorted(edits, reverse=True):
            repl = [" " * col + "pass"] if only else []
            lines[start - 1:end] = repl
        src = "\n".join(lines)
        lines = src.split("\n")
    cut = {}
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            row, col = tok.start
            before = lines[row - 1][:col]
            if before.strip() == "":
                drop.add(row - 1)
            else:
                cut[row - 1] = before.rstrip()
    out = []
    for i, ln in enumerate(lines):
        if i in drop:
            continue
        out.append(cut.get(i, ln))
    return "\n".join(out)


def rename_locals(src):
    """Rename assigned local variables to v1, v2, ... per function.

    Attribute names and keyword argument names are never touched since they
    aren't Name nodes. Function parameters stay put too, tests may call with
    keywords.
    """
    if not _parses(src):
        return src
    tree = ast.parse(src)
    taken = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    taken |= {a.arg for a in ast.walk(tree) if isinstance(a, ast.arg)}
    taken |= set(dir(builtins))
    counter = [0]

    def fresh():
        while True:
            counter[0] += 1
            name = f"v{counter[0]}"
            if name not in taken:
                taken.add(name)
                return name

    reps = []  # (lineno, col, old, new)
    for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        stored, banned = set(), set()
        for n in ast.walk(fn):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                stored.add(n.id)
            elif isinstance(n, (ast.Global, ast.Nonlocal)):
                banned |= set(n.names)
            elif isinstance(n, ast.ExceptHandler) and n.name:
                banned.add(n.name)
            elif isinstance(n, ast.alias):
                banned.add((n.asname or n.name).split(".")[0])
            elif isinstance(n, ast.arg):
                banned.add(n.arg)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n is not fn:
                banned.add(n.name)
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) \
                    and n.func.id in ("locals", "vars", "eval", "exec", "globals"):
                return src  # dynamic scope tricks, leave the whole file alone
        mapping = {}
        for name in sorted(stored - banned):
            mapping[name] = fresh()
        for n in ast.walk(fn):
            if isinstance(n, ast.Name) and n.id in mapping:
                reps.append((n.lineno, n.col_offset, n.id, mapping[n.id]))
    # a name may sit in two nested functions and get visited twice, keep the first
    seen, uniq = set(), []
    for r in reps:
        if (r[0], r[1]) not in seen:
            seen.add((r[0], r[1]))
            uniq.append(r)
    lines = src.split("\n")
    for lineno, col, old, new in sorted(uniq, reverse=True):
        ln = lines[lineno - 1]
        # col_offset is in utf-8 bytes
        b = ln.encode()
        assert b[col:col + len(old.encode())] == old.encode()
        lines[lineno - 1] = (b[:col] + new.encode() + b[col + len(old.encode()):]).decode()
    return "\n".join(lines)


ALL = {
    "black": format_black,
    "ruff": format_ruff,
    "strip": strip_comments,
    "rename": rename_locals,
}
