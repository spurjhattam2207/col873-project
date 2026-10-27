"""Keyed partition inside a candidate set (idea B in PLAN.md).

The head from headwm still says where to watermark (switch) and proposes candidates (its top-m
logits). A keyed hash of (key, previous h tokens, token) then splits the candidates into green and
red. The key never touches the switch or the candidate set, so a scored token is green with
probability gamma under any text that did not use the key. Close in spirit to STONE (Kim et al.,
EACL 2026 Findings), which also restricts the watermark to a subset of tokens; the keyed split of
a learned candidate set is the part we add. The hash is the one in src/kgw.py (Kirchenbauer et al.).
"""
import math

import torch

from src import kgw


def _cand_and_switch(head, windows, m):
    lg, sw = head(windows)
    return lg.topk(m, dim=-1).indices, torch.sigmoid(sw)


class KeyedProcessor:
    """HF logits processor: on switched positions add delta to the green members of the head's top-m."""

    def __init__(self, head, m=8, gamma=0.5, delta=2.0, thr=0.5, key=15485863, h=1):
        self.head, self.m, self.gamma, self.delta, self.thr, self.key, self.h = head, m, gamma, delta, thr, key, h

    @torch.no_grad()
    def __call__(self, input_ids, scores):
        C = self.head.C
        ids = input_ids[:, -C:]
        if ids.shape[1] < C:
            ids = torch.cat([torch.zeros(ids.shape[0], C - ids.shape[1], dtype=ids.dtype, device=ids.device), ids], 1)
        dev = next(self.head.parameters()).device
        cand, sw = _cand_and_switch(self.head, ids.to(dev), self.m)
        V = min(scores.shape[-1], self.head.vocab)
        for b in range(input_ids.shape[0]):
            if sw[b] <= self.thr or input_ids.shape[1] < self.h:
                continue
            seed = kgw.ctx_seed(input_ids[b, -self.h:].tolist(), self.key)
            green = kgw.green_mask(V, seed, self.gamma, dev)
            c = cand[b][cand[b] < V]
            c = c[green[c]]
            scores[b, c.to(scores.device)] += self.delta
        return scores


def detect_keyed(head, ids, m=8, gamma=0.5, thr=0.5, key=15485863, h=1, dedupe=False):
    """z over positions where the switch fires and the emitted token is in the head's top-m."""
    C = head.C
    ids = [int(t) for t in ids]
    if len(ids) < max(C, h) + 1:
        return dict(z=0.0, T=0, green=0)
    dev = next(head.parameters()).device
    start = max(C, h)
    W = torch.tensor([ids[i - C:i] for i in range(start, len(ids))], device=dev)
    tg = torch.tensor(ids[start:], device=dev)
    with torch.no_grad():
        cand, sw = [], []
        for i in range(0, len(W), 256):
            c, s = _cand_and_switch(head, W[i:i + 256], m)
            cand.append(c); sw.append(s)
        cand, sw = torch.cat(cand), torch.cat(sw)
    scored = (sw > thr) & (cand == tg[:, None]).any(1)
    seen, g, T = set(), 0, 0
    for j in torch.nonzero(scored).squeeze(1).tolist():
        i = start + j
        ctx = tuple(ids[i - h:i])
        if dedupe:
            if (ctx, ids[i]) in seen:
                continue
            seen.add((ctx, ids[i]))
        seed = kgw.ctx_seed(ctx, key)
        t = torch.tensor([ids[i]], dtype=torch.int64)
        hh = kgw._mix(kgw._mix(t * 7919 + seed) + seed)
        g += int((hh % 100003) < int(gamma * 100003))
        T += 1
    z = (g - gamma * T) / math.sqrt(T * gamma * (1 - gamma)) if T else 0.0
    return dict(z=z, T=T, green=g)
