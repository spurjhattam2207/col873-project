import sys

sys.path.insert(0, ".")
import torch

from src import kgw, sweet

V = 50


def _run(tau):
    torch.manual_seed(0)
    ids = torch.randint(0, V, (3, 5))
    scores = torch.randn(3, V)
    return sweet.SweetProcessor(V, tau=tau, delta=2.0)(ids, scores.clone()), kgw.KGWProcessor(V, delta=2.0)(ids, scores.clone()), scores


def test_tau_zero_is_kgw():
    s, k, _ = _run(0.0)
    assert torch.allclose(s, k)


def test_tau_above_max_entropy_is_unchanged():
    s, _, raw = _run(torch.log(torch.tensor(float(V))).item() + 1.0)
    assert torch.equal(s, raw)


def test_detector_tau_zero_matches_kgw():
    ids = [int(t) for t in torch.randint(0, V, (60,))]
    r = sweet.detect_sweet(ids, [1.0] * 60, 0.0, V)
    assert r["n"] == kgw.detect_ids(ids, V, dedupe=True)["n"] and abs(r["z"] - kgw.detect_ids(ids, V, dedupe=True)["z"]) < 1e-9
