import math

import numpy as np
import pytest

from ext import ewd
from src import kgw

IDS = [5, 9, 5, 9, 12, 7, 9, 12, 33, 5, 9, 14, 2, 8, 8, 8, 3, 91, 5, 9, 14, 6, 6, 1, 5, 7, 44, 12, 9, 20, 21, 5]


def test_uniform_weights_reproduce_kgw_z():
    r = kgw.detect_ids(IDS, 96640, h=1, key=ewd.KEY, dedupe=True)
    pairs = ewd.kgw_pairs(IDS)
    assert len(pairs) == r["n"] and sum(p[1] for p in pairs) == r["green"]
    for c in (1.0, 0.37):
        assert ewd.z_weighted(pairs, [c] * len(IDS), floor=0) == pytest.approx(r["z"])


def test_weights_change_z_and_floor_zeroes():
    pairs = ewd.kgw_pairs(IDS)
    w = np.linspace(0.1, 3, len(IDS))
    assert ewd.z_weighted(pairs, w, floor=0) != pytest.approx(ewd.z_weighted(pairs, [1] * len(IDS), floor=0))
    assert ewd.z_weighted(pairs, w, floor=10 ** 6) == 0.0
