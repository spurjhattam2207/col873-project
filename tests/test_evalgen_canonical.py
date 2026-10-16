"""Harness check: the dataset's own canonical solutions must all pass, garbage must fail."""
import pytest
from src import evalgen as E


@pytest.mark.parametrize("task", ["humaneval", "mbpp"])
def test_canonical_passes(task):
    probs, stop = E.load_task(task, limit=40)
    pre = "\n" if task == "humaneval" else ""
    comps = [[pre + p["canonical"]] for p in probs]
    res, syn = E.score(task, probs, comps)
    s = E.summarize(res, syn)
    assert s["pass1"] == 100.0, s
    assert s["syntax_err"] == 0.0


def test_garbage_fails():
    probs, _ = E.load_task("humaneval", limit=5)
    res, syn = E.score("humaneval", probs, [["\n    return None\n"], ["\n    return (\n"], ["\n    pass\n"], ["\n    x = \n"], ["\n    1/0\n"]])
    assert not any(any(r) for r in res)
    assert [s[0] for s in syn] == [False, True, False, True, False]
