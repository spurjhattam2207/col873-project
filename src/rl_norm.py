"""B-norm policy for RL (ideas A and C): the head picks where to bias and which candidates, the keyed norm rule picks green.

Rollouts use NormHeadProcessor: candidates are the top-m of the head's logits plus Gumbel noise keyed by (seed, step),
the switch gates the step, and a candidate gets the bias if its token class is green under the keyed lexical context.
biased_logprobs_norm replays the same policy for the update, with straight-through gradients into the head on the top-m
mask and the switch (the key rule has no parameters). Because the key, not the head, decides green, the head cannot
make human code look green.
"""
import ast
import bisect
import subprocess
import sys

import torch

from src import headwm, norm, transforms as T


class GreenCache:
    """Green mask over the vocabulary for the next token, from the lexed text so far; cached per (context, group)."""

    def __init__(self, vocab, key, gamma, size, device):
        self.v, self.key, self.gamma, self.size, self.dev = vocab, key, gamma, size, device
        self.c = {}

    def get(self, ctx, closed):
        k = (ctx, closed)
        if k not in self.c:
            self.c[k] = torch.from_numpy(self.v.green_mask(self.key, ctx, self.gamma, closed, self.size)).to(self.dev)
        return self.c[k]

    def row(self, units, c, h):
        """Boolean vector over the vocabulary, or None when there is no context yet."""
        out = None
        for closed in (True, False):
            ctx = norm.context_at(units, c, h, closed=closed)
            if len(ctx) >= h:
                g = self.get(ctx, closed)
                out = g if out is None else (out | g)
        return out


class NormHeadProcessor:
    """HF logits processor for rollouts under the B-norm policy (stochastic through the Gumbel noise)."""

    def __init__(self, head, vocab, cache, prompt_len, m=64, delta=2.0, thr=0.5, h=1, noise_seeds=None):
        self.head, self.v, self.cache, self.prompt_len = head, vocab, cache, prompt_len
        self.m, self.delta, self.thr, self.h, self.noise_seeds = m, delta, thr, h, noise_seeds

    @torch.no_grad()
    def __call__(self, input_ids, scores):
        C = self.head.C
        ids = input_ids[:, -C:]
        if ids.shape[1] < C:
            ids = torch.cat([torch.zeros(ids.shape[0], C - ids.shape[1], dtype=ids.dtype, device=ids.device), ids], 1)
        dev = next(self.head.parameters()).device
        lg, sw = self.head(ids.to(dev))
        V = min(scores.shape[-1], self.head.vocab)
        if self.noise_seeds is not None:
            pos = input_ids.shape[1] - self.prompt_len
            lg = lg + torch.stack([headwm.gumbel_at(sd, pos, lg.shape[-1], lg.device) for sd in self.noise_seeds])
        cand = lg.topk(self.m, dim=-1).indices
        fire = torch.sigmoid(sw) > self.thr
        for b in range(input_ids.shape[0]):
            if not fire[b]:
                continue
            text, _ = self.v.pieces(input_ids[b, self.prompt_len:].tolist())
            g = self.cache.row(norm.lex_units(text), len(text), self.h)
            if g is None:
                continue
            c = cand[b][cand[b] < V]
            scores[b, c[g[c]].to(scores.device)] += self.delta
        return scores


def biased_logprobs_norm(lm_logits, head, ids, vocab, cache, Lp, m=64, delta=2.0, thr=0.5, h=1, temp=1.0, seed=0):
    """Log-probs of the generated tokens ids[Lp:] under the biased LM, with straight-through gradients into the head.

    lm_logits: (L, V) frozen LM logits at positions Lp-1 .. Lp-1+L-1 (they predict the L generated tokens).
    The Gumbel noise at generation step j is keyed by (seed, j), the same as in the rollout.
    """
    C, L, start = head.C, lm_logits.shape[0], Lp - 1
    padded = torch.cat([torch.zeros(C - 1, dtype=ids.dtype, device=ids.device), ids[:start + L]])
    W = padded.unfold(0, C, 1)[start:start + L].to(lm_logits.device)
    hl, sw = head(W)
    hl = hl + torch.stack([headwm.gumbel_at(seed, j, hl.shape[-1], hl.device) for j in range(L)])
    hard = torch.zeros_like(hl).scatter_(-1, hl.topk(m, dim=-1).indices, 1.0)
    soft = torch.softmax(hl / temp, dim=-1)
    topm = hard - soft.detach() + soft
    sp = torch.sigmoid(sw.clamp(-3.0, 3.0))
    gate = (sp > thr).float() - sp.detach() + sp
    gen = ids[Lp:Lp + L].tolist()
    text, offs = vocab.pieces(gen)
    units = norm.lex_units(text)
    starts = [u[0] for u in units]
    V = lm_logits.shape[-1]
    G = torch.zeros(L, V, device=lm_logits.device)
    for j in range(L):
        c = offs[j]
        k = bisect.bisect_left(starts, c) - 1
        # the rollout lexed only the text before this step; the full text differs when a unit straddles or touches c
        # (a lone `def` lexes as a name until whitespace follows it)
        uj = norm.lex_units(text[:c]) if k >= 0 and units[k][1] >= c else units
        g = cache.row(uj, c, 1)
        if g is not None:
            G[j] = g.float()
    mask = topm * G[:, :hl.shape[-1]] * gate[:, None]
    full = torch.zeros(L, V, device=lm_logits.device, dtype=mask.dtype)
    full[:, :mask.shape[-1]] = mask
    logits = lm_logits.float() + delta * full
    return torch.log_softmax(logits, -1).gather(1, ids[Lp:Lp + L, None].to(logits.device)).squeeze(1)


def attack(name, src):
    """One of black, rename, strip, combo (strip, then rename, then black), as in scripts/attack_eval.py."""
    f = T.ALL
    if name == "combo":
        return f["black"](f["rename"](f["strip"](src)))
    return f[name](src)


def static_score(code):
    """Test-free reward ladder for idea C: 0 if it does not parse, 0.5 if ruff reports F-class errors, 1 if clean."""
    try:
        ast.parse(code)
    except (SyntaxError, ValueError):
        return 0.0
    p = subprocess.run([sys.executable, "-m", "ruff", "check", "--select", "F", "--isolated", "-q", "-"],
                       input=code, capture_output=True, text=True)
    return 1.0 if p.returncode == 0 else 0.5
