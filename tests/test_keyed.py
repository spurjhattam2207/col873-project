import random

import torch

from src import head as H, keyed


def mk(V=300, seed=0):
    torch.manual_seed(seed)
    h = H.Head(V, 2, d_model=32, nhead=4, layers=2, ff=64, dropout=0.0)
    with torch.no_grad():
        h.out.bias[-1] = 5.0  # switch on
    return h.eval()


def test_null_is_calibrated_on_arbitrary_text():
    """Ids the key never influenced: scored tokens are green about gamma of the time, z roughly N(0,1)."""
    head = mk()
    random.seed(1)
    zs = []
    for _ in range(150):
        ids = [random.randrange(300) for _ in range(120)]
        zs.append(keyed.detect_keyed(head, ids, m=300, dedupe=True)["z"])
    mean = sum(zs) / len(zs)
    var = sum((z - mean) ** 2 for z in zs) / len(zs)
    assert abs(mean) < 0.25 and 0.6 < var < 1.5, (mean, var)


def test_partial_candidate_set_still_calibrated():
    head = mk()
    random.seed(2)
    ts, gs = 0, 0
    for _ in range(100):
        ids = [random.randrange(300) for _ in range(120)]
        r = keyed.detect_keyed(head, ids, m=40)
        ts += r["T"]; gs += r["green"]
    assert ts > 200 and abs(gs / ts - 0.5) < 0.06, (gs, ts)


def test_watermark_is_detected():
    head = mk()
    V = 300
    table = torch.randn(V, V) * 1.5
    proc = keyed.KeyedProcessor(head, m=16, delta=3.0)
    ids = torch.zeros(1, 2, dtype=torch.long)
    torch.manual_seed(3)
    for _ in range(150):
        lg = proc(ids, table[ids[:, -1]].clone())
        ids = torch.cat([ids, torch.multinomial(torch.softmax(lg, -1), 1)], 1)
    z = keyed.detect_keyed(head, ids[0].tolist(), m=16)["z"]
    plain = keyed.detect_keyed(head, torch.randint(0, V, (150,)).tolist(), m=16)["z"]
    assert z > 3 and z > plain + 2, (z, plain)
