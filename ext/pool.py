"""Author-level pooling: one z-test over the distinct (context, token) pairs of N functions (counts are summed, z is not averaged)."""
import numpy as np


def pooled_z(recs, det, floor):
    """recs: list of per-function pair records (rec[det] = (pair ids, green, token idx)) or None. Pairs repeated across the
    pooled set count once (the pair id is global within one pairs file; green is a function of the pair)."""
    ids = [r[det][0] for r in recs if r is not None]
    if not ids:
        return 0.0
    g = np.concatenate([r[det][1] for r in recs if r is not None])
    ids = np.concatenate(ids)
    _, first = np.unique(ids, return_index=True)
    n = len(first)
    return float((g[first].sum() - n / 2) / np.sqrt(n / 4)) if n >= floor and n > 0 else 0.0
