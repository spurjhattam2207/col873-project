"""Scored (context, token) pairs with their green flag and token index, and plain / weighted z-scores.

Copies of kgw.count_green and norm.scored_pairs that also return the position of each first occurrence, so a per-token weight
can be attached. With uniform weights the weighted z equals the existing z exactly (tests in ext/tests).
"""
import math

import numpy as np

from src import kgw, norm

KEY = 15485863
GAMMA = 0.5


def kgw_pairs(ids, key=KEY, gamma=GAMMA, h=1):
    """[(pair key, green, token index)] for the distinct (context, token) pairs, first occurrence kept."""
    import torch
    ids = [int(t) for t in ids]
    seen, out = set(), []
    for i in range(h, len(ids)):
        ctx = tuple(ids[i - h:i])
        pk = (ctx, ids[i])
        if pk in seen:
            continue
        seen.add(pk)
        seed = kgw.ctx_seed(ctx, key)
        t = torch.tensor([ids[i]], dtype=torch.int64)
        hh = kgw._mix(kgw._mix(t * 7919 + seed) + seed)
        out.append((pk, bool(int((hh % 100003) < int(gamma * 100003))), i))
    return out


def norm_pairs(vocab, ids, variant="struct", key=KEY, gamma=GAMMA, h=1):
    """Same for KGW-norm: pair = (lexical context, class id). Copy of norm.scored_pairs with the token index."""
    text, offs = vocab.pieces(ids)
    units = norm.lex_units(text)
    out, seen = [], set()
    for i, (t, s) in enumerate(zip(ids, offs)):
        cid = int(vocab.cid[t])
        if cid == 0 or not norm.eligible(units, s, s + len(vocab.dec[t]), variant):
            continue
        ctx = norm.context_at(units, s, h, closed=bool(vocab.lead_ws[t]))
        if len(ctx) < h or (ctx, cid) in seen:
            continue
        seen.add((ctx, cid))
        out.append(((ctx, cid), bool(norm.class_u(norm.ctx_seed(key, ctx), cid) < gamma), i))
    return out


def z_plain(green, n, gamma=GAMMA):
    return (green - gamma * n) / math.sqrt(n * gamma * (1 - gamma)) if n else 0.0


def z_weighted(pairs, w, gamma=GAMMA, floor=20):
    """z_w = sum w (1[green] - gamma) / sqrt(gamma (1-gamma) sum w^2) over the distinct pairs; 0 under the floor.
    w: per-token weights indexed by the token index of each pair."""
    if len(pairs) < floor:
        return 0.0
    ww = np.array([w[i] for _, _, i in pairs], float)
    g = np.array([p[1] for p in pairs], float)
    den = math.sqrt(gamma * (1 - gamma) * (ww ** 2).sum())
    return float((ww * (g - gamma)).sum() / den) if den > 0 else 0.0
