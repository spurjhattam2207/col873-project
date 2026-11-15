import sys

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import attack_eval as A

SRC = '''def f(xs):
    """Sum things."""
    total = 0  # running sum
    for x in xs:
        total += x
    return total
'''


def test_body_drops_signature_and_docstring():
    b = A.body_text(SRC, "f")
    assert b.startswith("    total = 0")
    assert "def f" not in b and "Sum things" not in b


def test_body_survives_attacks():
    # the body after rename keeps its shape; strip removes the comment
    for a in ("black", "ruff", "strip", "rename", "combo"):
        b = A.body_text(A.attack(a, SRC), "f")
        assert b is not None and "return" in b


def test_unparsable_gives_none():
    assert A.body_text("def f(:\n  pass", "f") is None


def test_entry_falls_back_to_first_def():
    src = "def g():\n    return 1\n"
    assert A.body_text(src, "missing") == "    return 1"


def test_docstring_only_body_counts_as_empty():
    src = 'def f(x):\n    """doc"""\n'
    assert A.body_text(src, "f") is None
    assert A.body_text(A.attack("strip", src), "f") is None
