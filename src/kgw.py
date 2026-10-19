"""Green/red list watermark after Kirchenbauer et al. 2023 (A Watermark for LLMs).

Written from the paper, not copied. Differences: the green set is a keyed hash
of (previous h tokens, candidate token) so a green mask for a whole vocab is one
vectorised op, no per-step permutation. Detection counts green hits and
returns the one-proportion z-score.
"""
import math

import torch

P = 2147483647  # 2^31 - 1, keeps every product below 2^62 in int64


def _mix(x):
    x = (x * 1103515245 + 12345) % P
    x = (x * x + 0x9E3779B) % P
    return (x * 69069 + 1) % P


def ctx_seed(prev, key):
    """prev: list/1d tensor of the previous h token ids (python ints)."""
    s = key % P
    for t in prev:
        s = _mix(s + int(t) + 1)
    return s


def green_mask(vocab, seed, gamma, device="cpu"):
    tok = torch.arange(vocab, device=device, dtype=torch.int64)
    h = _mix(_mix(tok * 7919 + seed) + seed)
    return (h % 100003) < int(gamma * 100003)


class KGWProcessor:
    """HF LogitsProcessor: add delta to the green tokens given the last h tokens."""

    def __init__(self, vocab, gamma=0.5, delta=2.0, h=1, key=15485863):
        self.vocab, self.gamma, self.delta, self.h, self.key = vocab, gamma, delta, h, key

    def __call__(self, input_ids, scores):
        for b in range(input_ids.shape[0]):
            if input_ids.shape[1] < self.h:
                continue
            seed = ctx_seed(input_ids[b, -self.h:].tolist(), self.key)
            m = green_mask(scores.shape[-1], seed, self.gamma, scores.device)
            scores[b] = scores[b] + self.delta * m.to(scores.dtype)
        return scores


def count_green(ids, vocab, gamma=0.5, h=1, key=15485863, dedupe=False):
    """Returns (green hits, scored tokens). Tokens with fewer than h predecessors are skipped."""
    ids = [int(t) for t in ids]
    seen, g, n = set(), 0, 0
    for i in range(h, len(ids)):
        ctx = tuple(ids[i - h:i])
        if dedupe:
            if (ctx, ids[i]) in seen:
                continue
            seen.add((ctx, ids[i]))
        seed = ctx_seed(ctx, key)
        # single token lookup, same function as the vector version
        t = torch.tensor([ids[i]], dtype=torch.int64)
        hh = _mix(_mix(t * 7919 + seed) + seed)
        g += int((hh % 100003) < int(gamma * 100003))
        n += 1
    return g, n


def zscore(g, n, gamma=0.5):
    if n == 0:
        return float("nan")
    return (g - gamma * n) / math.sqrt(n * gamma * (1 - gamma))


def detect_ids(ids, vocab, gamma=0.5, h=1, key=15485863, dedupe=False):
    g, n = count_green(ids, vocab, gamma, h, key, dedupe)
    return dict(green=g, n=n, z=zscore(g, n, gamma))
