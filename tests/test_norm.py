import sys

sys.path.insert(0, ".")
from src import norm, transforms as T

FUNCS = [
    '''def total(xs):
    """Add them."""
    s = 0  # running
    for x in xs:
        s += x
    return s
''',
    '''def shadow(xs):
    sum = 0
    for max in xs:
        sum += max
    return sum
''',
    '''def fmt(name, n):
    out = f"{name}-{n}"
    return out + 'x' "y"
''',
    '''def has_close(numbers, threshold):
    for i, a in enumerate(numbers):
        for j, b in enumerate(numbers):
            if i != j and abs(a - b) < threshold:
                return True
    return False
''',
]


def norms(src):
    return [u[2] for u in norm.lex_units(src)]


def test_units_invariant_under_every_attack():
    for src in FUNCS:
        base = norms(src)
        for name, f in {**T.ALL, "combo": lambda s: T.format_black(T.rename_locals(T.strip_comments(s)))}.items():
            assert norms(f(src)) == base, (name, src)


def test_norm_values():
    assert norms("x = foo(1, 'a')  # c") == ["ID", "=", "ID", "(", "NUM", ",", "STR", ")"]
    assert norms("return not x or len(y)") == ["return", "not", "ID", "or", "len", "(", "ID", ")"]


def test_context_skips_growing_unit():
    text = "def f(res"
    u = norm.lex_units(text)
    assert norm.context_at(u, len(text), 2, skip=()) == ("ID", "(")  # `res` ends at c, dropped
    assert norm.context_at(u, len(text), 3, skip=()) == ("def", "ID", "(")
    assert norm.context_at(u, len(text) + 1, 2, skip=()) == ("(", "ID")  # a space after it closes the unit
    assert norm.context_at(u, len(text), 2) == ("def", "ID")  # parentheses skipped by default


def test_context_ignores_whitespace_and_comments():
    a, b = "x = (1 +\n 2) ", "x=(1+2)  # hi"
    ua, ub = norm.lex_units(a), norm.lex_units(b)
    assert norm.context_at(ua, len(a), 3, skip=()) == norm.context_at(ub, 9, 3, skip=()) == ("+", "NUM", ")")


def test_redundant_parens_do_not_change_context():
    a, b = "return (a + b) ", "return a + b "
    assert norm.context_at(norm.lex_units(a), len(a), 3) == norm.context_at(norm.lex_units(b), len(b), 3) == ("ID", "+", "ID")
