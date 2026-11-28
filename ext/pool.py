"""Author-level pooling: one z-test over the distinct (context, token) pairs of N functions (counts are summed, z is not averaged)."""
import numpy as np


def pooled_counts(recs, det):
    """(green, distinct pairs) of the pooled set."""
    recs = [r for r in recs if r is not None]
    if not recs:
        return 0, 0
    ids = np.concatenate([r[det][0] for r in recs])
    g = np.concatenate([r[det][1] for r in recs])
    _, first = np.unique(ids, return_index=True)
    return int(g[first].sum()), len(first)


def z_of(g, n, floor):
    return float((g - n / 2) / np.sqrt(n / 4)) if n >= floor and n > 0 else 0.0


def pooled_z(recs, det, floor):
    """recs: list of per-function pair records (rec[det] = (pair ids, green, token idx)) or None. Pairs repeated across the
    pooled set count once (the pair id is global within one pairs file; green is a function of the pair)."""
    return z_of(*pooled_counts(recs, det), floor)
