import ast
from src import transforms as T

SAMPLE = '''\
def total(xs, bias=0):
    """sum with a bias"""
    acc = bias  # start here
    # loop
    for item in xs:
        acc += item
    sq = [y * y for y in xs]
    try:
        d = dict(a=acc)
    except ValueError as e:
        raise e
    return acc + len(sq) + d["a"]
'''


def run(src):
    ns = {}
    exec(src, ns)
    return ns["total"]([1, 2, 3], bias=2)


def test_rename_keeps_behaviour_and_signature():
    out = T.rename_locals(SAMPLE)
    assert run(out) == run(SAMPLE)
    assert "acc" not in out and "item" not in out and "sq" not in out
    assert "bias" in out and "a=" in out   # param and kwarg survive


def test_strip():
    out = T.strip_comments(SAMPLE)
    assert "#" not in out and "sum with" not in out
    assert run(out) == run(SAMPLE)


def test_strip_docstring_only_body():
    src = 'def f():\n    """hi"""\n'
    out = T.strip_comments(src)
    ast.parse(out)
    assert "hi" not in out


def test_formatters_preserve_behaviour():
    ugly = "def total(xs,bias=0):\n  return sum(xs)+bias\n"
    for fn in (T.format_black, T.format_ruff):
        out = fn(ugly)
        assert out != ugly
        assert run(out) == 8


def test_garbage_passes_through():
    bad = "def (:"
    for fn in T.ALL.values():
        assert fn(bad) == bad
