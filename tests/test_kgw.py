import random
import torch
from src import kgw


def test_mask_fraction_close_to_gamma():
    m = kgw.green_mask(50000, seed=12345, gamma=0.5)
    assert abs(m.float().mean().item() - 0.5) < 0.01
    m = kgw.green_mask(50000, seed=999, gamma=0.25)
    assert abs(m.float().mean().item() - 0.25) < 0.01


def test_vector_and_scalar_lookup_agree():
    seed = kgw.ctx_seed([7], 1)
    m = kgw.green_mask(1000, seed, 0.5)
    for tok in (0, 5, 77, 999):
        g, n = kgw.count_green([7, tok], 1000, 0.5, h=1, key=1)
        assert g == int(m[tok])


def test_null_z_is_standard_normal():
    random.seed(0)
    zs = []
    for _ in range(300):
        ids = [random.randrange(50000) for _ in range(200)]
        zs.append(kgw.detect_ids(ids, 50000)["z"])
    mean = sum(zs) / len(zs)
    var = sum((z - mean) ** 2 for z in zs) / len(zs)
    assert abs(mean) < 0.2 and 0.7 < var < 1.3


def test_watermarked_sampling_is_detected():
    torch.manual_seed(0)
    V = 5000
    proc = kgw.KGWProcessor(V, delta=3.0)
    ids = torch.tensor([[1]])
    for _ in range(200):
        logits = torch.randn(1, V)  # high entropy, the easy case
        logits = proc(ids, logits)
        nxt = torch.multinomial(torch.softmax(logits, -1), 1)
        ids = torch.cat([ids, nxt], 1)
    z = kgw.detect_ids(ids[0].tolist(), V)["z"]
    assert z > 6
    assert kgw.detect_ids(ids[0].tolist(), V, key=7)["z"] < 4  # wrong key


def test_dedupe_drops_repeats():
    ids = [3, 4] * 50
    g, n = kgw.count_green(ids, 100, dedupe=True)
    assert n == 2  # (3,4) and (4,3)
