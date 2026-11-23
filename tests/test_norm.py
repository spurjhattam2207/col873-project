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


import numpy as np
import pytest


@pytest.fixture(scope="module")
def vocab():
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True, local_files_only=True)
    except Exception:
        pytest.skip("OpenCoder tokenizer not cached")
    return tok, norm.NormVocab(tok)


def test_class_u_scalar_matches_vector_and_is_stable():
    seed = norm.ctx_seed(7, ("for", "ID"))
    vec = norm.class_u_vec(seed, 40)
    assert all(norm.class_u(seed, c) == vec[c] for c in range(40))
    assert seed == norm.ctx_seed(7, ("for", "ID")) != norm.ctx_seed(8, ("for", "ID"))
    assert 0.4 < vec.mean() < 0.6


def test_green_mask_splits_by_whitespace_group(vocab):
    tok, v = vocab
    closed = v.green_mask(1, ("return",), 0.5, True)
    opened = v.green_mask(1, ("return",), 0.5, False)
    assert closed.any() and opened.any() and not (closed & opened).any()
    assert not closed[~v.lead_ws].any() and not opened[v.lead_ws].any()
    assert not closed[v.cid == 0].any()


def test_detector_same_after_strip_and_rename(vocab):
    tok, v = vocab
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    for src in FUNCS:
        ref = norm.detect_norm(v, enc(src), h=1)
        for name in ("strip", "rename"):
            r = norm.detect_norm(v, enc(T.ALL[name](src)), h=1)
            assert (r["green"], r["n"]) == (ref["green"], ref["n"]), (name, src)


def test_generation_and_detection_contexts_agree(vocab):
    tok, v = vocab
    a = t = 0
    for src in FUNCS:
        x, y = norm.context_agreement(v, tok.encode(src, add_special_tokens=False), h=1)
        a, t = a + x, t + y
    assert t > 20 and a == t


def test_processor_green_matches_detector(vocab):
    """The mask used while generating and the draw used while detecting agree token by token."""
    import torch
    tok, v = vocab
    ids = tok.encode(FUNCS[3] + FUNCS[0], add_special_tokens=False)
    text, offs = v.pieces(ids)
    units = norm.lex_units(text)
    proc = norm.NormProcessor(v, 0, h=1, gamma=0.5, delta=1.0, key=3)
    size = len(v.dec) + 99
    checked = agree = 0
    for i, t in enumerate(ids):
        if v.cid[t] == 0 or not norm.eligible(units, offs[i], offs[i] + len(v.dec[t])):
            continue
        det_ctx = norm.context_at(units, offs[i], 1, closed=bool(v.lead_ws[t]))
        if len(det_ctx) < 1:
            continue
        scores = proc(torch.tensor([ids[:i]]), torch.zeros(1, size))[0]
        det_green = norm.class_u(norm.ctx_seed(3, det_ctx), int(v.cid[t])) < 0.5
        checked += 1
        agree += bool(scores[t] > 0) == det_green
    assert checked > 30 and agree == checked
    assert proc(torch.tensor([[]], dtype=torch.long), torch.zeros(1, size)).abs().sum() == 0  # no context yet


def test_keyed_norm_processor_matches_detector(vocab):
    """With the switch always on and every token a candidate, B-norm reduces to KGW-norm on the pairs the head can see."""
    import torch
    from src import head as H, keyed
    tok, v = vocab
    n = len(v.dec)
    head = H.Head(n, 2, d_model=16, nhead=2, layers=1, ff=32).eval()
    with torch.no_grad():
        head.out.bias[-1] = 50.0
    ids = tok.encode(FUNCS[3] + FUNCS[0], add_special_tokens=False)
    proc = keyed.NormKeyedProcessor(head, v, 0, m=n, delta=1.0, key=3)
    r = keyed.detect_keyed_norm(head, v, ids, m=n, key=3)
    want = norm.scored_pairs(v, ids[2:], 1)  # the detector starts after the head's 2-token window
    assert r["T"] > 20 and abs(r["T"] - len(want)) <= 3
    text, offs = v.pieces(ids)
    units = norm.lex_units(text)
    checked = agree = 0
    for i in range(2, len(ids)):
        t = ids[i]
        if v.cid[t] == 0 or not norm.eligible(units, offs[i], offs[i] + len(v.dec[t])):
            continue
        ctx = norm.context_at(units, offs[i], 1, closed=bool(v.lead_ws[t]))
        if len(ctx) < 1:
            continue
        sc = proc(torch.tensor([ids[:i]]), torch.zeros(1, n))[0]
        checked += 1
        agree += bool(sc[t] > 0) == (norm.class_u(norm.ctx_seed(3, ctx), int(v.cid[t])) < 0.5)
    assert checked > 20 and agree == checked


def test_struct_only_processor_handles_size_mismatch(vocab):
    """Model output size can differ from len(tokenizer); struct_only must still broadcast."""
    import torch
    tok, v = vocab
    ids = tok.encode(FUNCS[0], add_special_tokens=False)[:8]
    for size in (len(v.dec) - 50, len(v.dec) + 99):
        out = norm.NormProcessor(v, 0, delta=1.0, key=3, struct_only=True)(torch.tensor([ids]), torch.zeros(1, size))
        assert out.shape == (1, size) and out.sum() > 0


def test_other_languages_units_are_formatting_invariant():
    """Java and JS lex into the same units whatever the spacing, and use_lang restores python for later tests."""
    try:
        norm.use_lang("java")
        a = [u[2] for u in norm.lex_units("int f(int x){ return x+1; }")]
        b = [u[2] for u in norm.lex_units("int  f( int y )\n{\n    return y + 2;\n}")]
        assert a == b and "return" in a and "ID" in a and "NUM" in a
        norm.use_lang("javascript")
        a = [u[2] for u in norm.lex_units("const f = (x) => { return x + 1 }")]
        b = [u[2] for u in norm.lex_units("const g=(y)=>{return y+2;}")]
        assert a == [u for u in b] or [x for x in a if x != ";"] == [x for x in b if x != ";"]
    finally:
        norm.use_lang("python")


def test_detect_cli_short_file_and_pvalue(tmp_path, capsys):
    from src import detect
    f = tmp_path / "a.py"
    f.write_text("def f(x):\n    return x + 1\n")
    detect.main([str(f), "--method", "kgw-norm"])
    assert "too short" in capsys.readouterr().out
    assert abs(detect.pvalue(0.0) - 0.5) < 1e-9 and detect.pvalue(4.0) < 1e-4
    assert detect.body_of('def g(a):\n    """doc"""\n    return a\n') == "    return a"


def test_rl_replay_matches_rollout_policy(vocab):
    """The update replays the rollout policy: same Gumbel noise, same top-m, same green mask, same switch."""
    import torch
    from src import head as H, rl_norm
    tok, v = vocab
    n = len(v.dec)
    torch.manual_seed(0)
    head = H.Head(n, 2, d_model=16, nhead=2, layers=1, ff=32).eval()
    with torch.no_grad():
        head.out.bias[-1] = 1.0  # switch mostly on, so the green mask matters
    cache = rl_norm.GreenCache(v, 3, 0.5, n, torch.device("cpu"))
    prompt = tok.encode("def f(xs):\n", add_special_tokens=False)
    gen = tok.encode(FUNCS[3], add_special_tokens=False)[:40]
    ids = torch.tensor(prompt + gen)
    Lp, L, seed = len(prompt), len(gen), 7
    lm = torch.zeros(L, n)
    replay = rl_norm.biased_logprobs_norm(lm, head, ids, v, cache, Lp, m=64, delta=2.0, thr=0.5, seed=seed)
    roll = []
    for j in range(L):
        proc = rl_norm.NormHeadProcessor(head, v, cache, Lp, m=64, delta=2.0, thr=0.5, noise_seeds=[seed])
        sc = proc(ids[None, :Lp + j], torch.zeros(1, n))
        roll.append(torch.log_softmax(sc[0], -1)[gen[j]])
    assert torch.allclose(replay.detach(), torch.stack(roll), atol=1e-4)
    assert (replay.detach() != -torch.log(torch.tensor(float(n)))).any()  # the bias is not a no-op
