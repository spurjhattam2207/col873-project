"""C2: held-out mechanical attacks never used at selection time. Each takes program source and returns source (unchanged if it
cannot apply; apply_all reports which). Selection simulated black+strip+rename(v1,v2..) only.

  yapf      : yapf (pep8 style) reformatting, a different formatter from black/ruff
  rename_w  : rename locals to random English words (own seed; selection used v1, v2, ...)
  swap      : swap adjacent independent simple statements (AST def-use check, only when provably safe)
  unused    : insert three unused assignments between top-level statements of the entry function
"""
import ast
import random

WORDS = """apple river stone cloud tiger maple ember frost harbor lantern meadow orchid pebble quartz raven saddle thistle
umber velvet willow yonder zephyr anchor bridge candle dagger eagle falcon garden hammer island jungle kettle ladder mirror
needle oyster parcel quiver rabbit signal timber useful violet walnut pillow basket copper dolphin engine feather glacier
hollow icicle jasmine kernel lemon marble nutmeg olive pepper quince rocket sunset tunnel urchin vessel whisper yellow
zenith acorn breeze cactus dune elmwood fjord gravel heron ivory juniper koala lagoon mango nectar opal prairie quill""".split()
KW = {"None", "True", "False"}


def yapf(src):
    from yapf.yapflib.yapf_api import FormatCode
    try:
        ast.parse(src)
        out, _ = FormatCode(src, style_config="pep8")
        return out
    except Exception:
        return src


def rename_words(src, seed=1):
    """Copy of transforms.rename_locals with random English words instead of v1, v2, ..."""
    import builtins
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src
    rng = random.Random(seed)
    taken = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    taken |= {a.arg for a in ast.walk(tree) if isinstance(a, ast.arg)}
    taken |= set(dir(builtins))
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {k.arg for n in ast.walk(tree) if isinstance(n, ast.Call) for k in n.keywords if k.arg}

    def fresh():
        while True:
            name = rng.choice(WORDS) + (f"_{rng.randint(1, 9)}" if rng.random() < 0.3 else "")
            if name not in taken and name not in attrs:
                taken.add(name)
                return name

    reps = []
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
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("locals", "vars", "eval", "exec", "globals"):
                return src
        mapping = {name: fresh() for name in sorted(stored - banned)}
        for n in ast.walk(fn):
            if isinstance(n, ast.Name) and n.id in mapping:
                reps.append((n.lineno, n.col_offset, n.id, mapping[n.id]))
    seen, uniq = set(), []
    for r in reps:
        if (r[0], r[1]) not in seen:
            seen.add((r[0], r[1]))
            uniq.append(r)
    lines = src.split("\n")
    for lineno, col, old, new in sorted(uniq, reverse=True):
        b = lines[lineno - 1].encode()
        assert b[col:col + len(old.encode())] == old.encode()
        lines[lineno - 1] = (b[:col] + new.encode() + b[col + len(old.encode()):]).decode()
    return "\n".join(lines)


_SAFE_BIN = (ast.Add, ast.Sub, ast.Mult, ast.BitAnd, ast.BitOr, ast.BitXor)
_PURE = (ast.Constant, ast.Name, ast.Load, ast.Tuple, ast.List, ast.Set, ast.UnaryOp, ast.Not, ast.USub, ast.UAdd, ast.Compare,
         ast.BoolOp, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.operator)


def _pure_assign(s):
    """Simple `name = expr` whose expression cannot raise or touch state other than reading names."""
    if not (isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name)):
        return None
    for n in ast.walk(s.value):
        if isinstance(n, ast.BinOp) and not isinstance(n.op, _SAFE_BIN):
            return None
        if not isinstance(n, _PURE + (ast.BinOp,)):
            return None
        if isinstance(n, ast.Name) and n.id in {"__import__"}:
            return None
    reads = {n.id for n in ast.walk(s.value) if isinstance(n, ast.Name)}
    return s.targets[0].id, reads


def swap_independent(src):
    """Swap adjacent pure assignments that share no names (writes disjoint from reads and writes of the other)."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src
    lines = src.split("\n")
    swaps = []
    for node in ast.walk(tree):
        for field in ("body", "orelse", "finalbody"):
            blk = getattr(node, field, None)
            if not isinstance(blk, list):
                continue
            i = 0
            while i + 1 < len(blk):
                a, b = blk[i], blk[i + 1]
                pa, pb = _pure_assign(a), _pure_assign(b)
                if pa and pb and b.lineno == a.end_lineno + 1 and a.lineno == a.end_lineno and b.lineno == b.end_lineno \
                        and pa[0] != pb[0] and pa[0] not in pb[1] and pb[0] not in pa[1] and lines[a.lineno - 1][:a.col_offset].strip() == "":
                    swaps.append((a.lineno, b.lineno))
                    i += 2
                else:
                    i += 1
    for la, lb in swaps:
        lines[la - 1], lines[lb - 1] = lines[lb - 1], lines[la - 1]
    return "\n".join(lines)


def insert_unused(src, seed=1, k=3):
    """Insert k unused assignments before randomly chosen top-level statements of the entry function body."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src
    defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if not defs:
        return src
    fn = defs[-1]
    body = fn.body[1:] if fn.body and isinstance(fn.body[0], ast.Expr) and isinstance(getattr(fn.body[0], "value", None), ast.Constant) and isinstance(fn.body[0].value.value, str) else fn.body
    if not body:
        return src
    rng = random.Random(seed)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    at = sorted(rng.sample(range(len(body)), min(k, len(body))), reverse=True)
    lines = src.split("\n")
    for n, idx in enumerate(at):
        st = body[idx]
        first = min([st.lineno] + [d.lineno for d in getattr(st, "decorator_list", [])])
        nm = f"unused_{n + 1}"
        while nm in names:
            nm += "_"
        lines.insert(first - 1, " " * st.col_offset + f"{nm} = {rng.randint(0, 9)}")
    return "\n".join(lines)


ATTACKS2 = {"yapf": yapf, "rename_w": rename_words, "swap": swap_independent, "unused": insert_unused}
