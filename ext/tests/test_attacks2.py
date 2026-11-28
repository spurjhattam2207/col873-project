import ast

from ext import attacks2 as A

SRC = '''def f(xs, k):
    """doc"""
    total = 0
    count = len(xs)
    lo = k + 1
    hi = k * 2
    for x in xs:
        total += x
    return total, count, lo, hi
'''


def test_swap_preserves_semantics_and_changes_text():
    out = A.swap_independent(SRC)
    assert out != SRC
    ns1, ns2 = {}, {}
    exec(SRC, ns1), exec(out, ns2)
    assert ns1["f"]([1, 2, 3], 4) == ns2["f"]([1, 2, 3], 4)


def test_swap_skips_dependent_statements():
    src = "def f(a):\n    x = a + 1\n    y = x + 1\n    return y\n"
    assert A.swap_independent(src) == src


def test_rename_and_unused_keep_behaviour():
    for fn in (A.rename_words, A.insert_unused, A.yapf):
        out = fn(SRC)
        ns = {}
        exec(out, ns)
        assert ns["f"]([1, 2, 3], 4) == (6, 3, 5, 8)
        ast.parse(out)
    assert A.rename_words(SRC) != SRC and A.insert_unused(SRC) != SRC
