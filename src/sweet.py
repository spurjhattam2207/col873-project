"""SWEET baseline (Lee et al., 2024): KGW applied only where the next-token entropy is at least tau.

Generation skips low-entropy positions; detection recomputes the entropy with the same model and
scores only positions at or above tau. Green list and hash are the ones in src/kgw.py.
"""
import math

import torch

from src import kgw


def entropy(logits):
    """Shannon entropy in nats of softmax(logits), last dim."""
    lp = torch.log_softmax(logits.float(), -1)
    return -(lp.exp() * lp).sum(-1)


class SweetProcessor(kgw.KGWProcessor):
    """KGW bias on rows whose entropy (before the bias) is at least tau."""

    def __init__(self, vocab, tau=0.0, **kw):
        super().__init__(vocab, **kw)
        self.tau = tau

    def __call__(self, input_ids, scores):
        keep = entropy(scores) >= self.tau
        biased = super().__call__(input_ids, scores.clone())
        return torch.where(keep[:, None], biased, scores)


def detect_sweet(ids, ent, tau, vocab, gamma=0.5, h=1, key=15485863, dedupe=True):
    """ent[i] is the model's entropy at the step that produced ids[i]. Scores tokens with ent >= tau."""
    ids = [int(t) for t in ids]
    seen, g, n = set(), 0, 0
    for i in range(h, len(ids)):
        if ent[i] < tau:
            continue
        ctx = tuple(ids[i - h:i])
        if dedupe:
            if (ctx, ids[i]) in seen:
                continue
            seen.add((ctx, ids[i]))
        g += kgw.count_green([*ctx, ids[i]], vocab, gamma, h, key)[0]
        n += 1
    z = (g - gamma * n) / math.sqrt(n * gamma * (1 - gamma)) if n else 0.0
    return dict(green=g, n=n, z=z)
