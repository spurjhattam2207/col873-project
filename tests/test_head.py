import torch
from src import head as H


def test_shapes_and_switch_column():
    m = H.Head(vocab=50, context_width=2, d_model=32, nhead=4, layers=2, ff=64)
    lg, sw = m(torch.randint(0, 50, (7, 2)))
    assert lg.shape == (7, 50) and sw.shape == (7,)


def test_build_examples_alignment_and_dedupe():
    rec = [{"ids": [1, 2, 3, 1, 2, 3], "ent": [0, 0, 0.5, 2.0, 0.1, 0.2]}]
    W, T, E = H.build_examples(rec, C=2)
    # (1,2)->3, (2,3)->1, (3,1)->2, then (1,2)->3 repeats and is dropped
    assert W.tolist() == [[1, 2], [2, 3], [3, 1]] and T.tolist() == [3, 1, 2]
    assert torch.allclose(E, torch.tensor([0.5, 2.0, 0.1]))
    W2, _, _ = H.build_examples(rec, C=2, dedupe=False)
    assert len(W2) == 4


def test_sft_learns_a_deterministic_pattern():
    torch.manual_seed(0)
    # next token is a fixed function of the window, entropy high when the window starts with 0
    N, V = 600, 20
    W = torch.randint(0, V, (N, 2))
    T = (W[:, 0] + W[:, 1]) % V
    E = (W[:, 0] == 0).float() * 2.0
    m = H.Head(V, 2, d_model=64, nhead=4, layers=2, ff=128, dropout=0.0)
    hist = H.train_sft(m, W, T, E, epochs=60, bs=128, lr=3e-3, log=lambda *_: None)
    assert hist[-1]["switch_acc"] > 0.9
    assert hist[-1]["val_ce"] < hist[0]["val_ce"]
