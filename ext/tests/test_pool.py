import numpy as np
import pytest

from ext import core, ewd, pool


def rec(ids, green):
    return {"kgw": (np.array(ids, np.int32), np.array(green, bool), np.arange(len(ids), dtype=np.int32))}


def test_n1_equals_per_function_z():
    r = rec(range(30), [1, 0, 1, 1, 0] * 6)
    for floor in (5, 20, 31):
        assert pool.pooled_z([r], "kgw", floor) == pytest.approx(core.z_plain(r, "kgw", floor))


def test_shared_pairs_counted_once_and_counts_are_summed():
    a, b = rec([1, 2, 3, 4], [1, 1, 0, 0]), rec([3, 4, 5, 6], [0, 0, 1, 1])
    # distinct pairs 1..6: green = 4 of 6
    assert pool.pooled_z([a, b], "kgw", 0) == pytest.approx(ewd.z_plain(4, 6))
