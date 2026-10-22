"""Watermark rule driven by the trained head, plus the GRPO pieces for training it.

Follows CodeTracer (Guo et al., TimeLovercc/CodeTracer): green = top gamma*V of
the head's logits given the last C tokens, switch gates which positions count.
Training uses straight-through estimators on the hard top-k mask and on the switch.
"""
import math

import torch


def windows_for(ids, C, pad_id=0):
    """ids: (L,) -> (L, C) windows of the C tokens before each position (left padded)."""
    ids = torch.as_tensor(ids)
    padded = torch.cat([torch.full((C,), pad_id, dtype=ids.dtype, device=ids.device), ids])
    return padded.unfold(0, C, 1)[:ids.shape[0]]  # window i = padded[i:i+C] = tokens before ids[i]


@torch.no_grad()
def green_and_switch(head, windows, targets, gamma, chunk=256):
    """Is each target in the head's top gamma*V, and the switch prob at that position."""
    k = max(1, int(head.vocab * gamma))
    g, s = [], []
    for i in range(0, len(windows), chunk):
        lg, sw = head(windows[i:i + chunk])
        kth = lg.topk(k, dim=-1).values[:, -1:]
        tl = lg.gather(1, targets[i:i + chunk, None])
        g.append((tl >= kth).squeeze(1))
        s.append(torch.sigmoid(sw))
    return torch.cat(g), torch.cat(s)


def detect(head, ids, gamma=0.5, thr=0.5, dedupe=False, device=None):
    """z-score over switched positions after the first C tokens. Returns dict(z, T, green)."""
    C = head.C
    ids = torch.as_tensor(ids, dtype=torch.long)
    if len(ids) < C + 1:
        return dict(z=0.0, T=0, green=0, invalid=True)
    dev = device or next(head.parameters()).device
    head.eval()
    W = torch.stack([ids[i - C:i] for i in range(C, len(ids))]).to(dev)
    tg = ids[C:].to(dev)
    green, sw = green_and_switch(head, W, tg, gamma)
    keep = sw > thr
    if dedupe:
        seen, m = set(), []
        for i in range(len(tg)):
            key = (tuple(W[i].tolist()), int(tg[i]))
            m.append(key not in seen)
            seen.add(key)
        keep = keep & torch.tensor(m, device=dev)
    T = int(keep.sum())
    if T == 0:
        return dict(z=0.0, T=0, green=0)
    g = int((green & keep).sum())
    return dict(z=(g - gamma * T) / math.sqrt(T * gamma * (1 - gamma)), T=T, green=g)


def gumbel_at(seed, pos, V, device):
    """The Gumbel noise used at one position of one rollout. Same (seed, pos) always gives the
    same noise, so the training pass can replay exactly what the rollout sampled with."""
    g = torch.Generator(device=device)
    g.manual_seed(int(seed) * 1000003 + int(pos))
    u = torch.rand(V, generator=g, device=device)
    return -torch.log(-torch.log(u + 1e-10) + 1e-10)


class HeadProcessor:
    """HF logits processor: add delta to head-green tokens where the switch fires.

    If noise_seeds is given (one int per batch row) the green set is taken from head logits plus
    Gumbel noise keyed by (seed, position), the stochastic policy that training replays.
    Without it the green set is the plain top-k, which is what the detector uses."""

    def __init__(self, head, gamma=0.5, delta=2.0, thr=0.5, noise_seeds=None, prompt_len=1):
        self.head, self.gamma, self.delta, self.thr = head, gamma, delta, thr
        self.noise_seeds = noise_seeds
        self.prompt_len = prompt_len  # padded prompt length of the batch, so noise is keyed by generation step

    @torch.no_grad()
    def __call__(self, input_ids, scores):
        C = self.head.C
        ids = input_ids[:, -C:]
        if ids.shape[1] < C:
            ids = torch.cat([torch.zeros(ids.shape[0], C - ids.shape[1], dtype=ids.dtype, device=ids.device), ids], 1)
        lg, sw = self.head(ids.to(next(self.head.parameters()).device))
        k = max(1, int(self.head.vocab * self.gamma))
        if self.noise_seeds is not None:
            pos = input_ids.shape[1] - self.prompt_len
            lg = lg + torch.stack([gumbel_at(sd, pos, lg.shape[-1], lg.device) for sd in self.noise_seeds])
        kth = lg.topk(k, dim=-1).values[:, -1:]
        mask = (lg >= kth).to(scores.dtype) * (torch.sigmoid(sw) > self.thr).to(scores.dtype)[:, None]
        V = min(scores.shape[-1], mask.shape[-1])
        scores[:, :V] = scores[:, :V] + self.delta * mask[:, :V].to(scores.device)
        return scores


def biased_logprobs(lm_logits, head, ids, gamma=0.5, delta=2.0, thr=0.5, temp=1.0, noise=True, seed=None,
                    start=0):
    """Log-probs of ids[start+1 : start+L+1] under the head-biased LM, with STE gradients into the head.

    lm_logits: (L, V) frozen LM logits for positions start..start+L-1. With start = prompt_len - 1
    this scores exactly the generated tokens; the noise at row j is keyed by j, the generation step.
    Mirrors CodeTracer's WatermarkedModel.forward: hard top-k mask over head logits plus
    Gumbel noise, softmax gradient through it, and a clamped switch with its own STE.
    """
    C = head.C
    L = lm_logits.shape[0]
    # position j of the LM predicts ids[j+1]; the head predicts the same token from the C
    # tokens ending at j, i.e. ids[j-C+1 .. j]
    padded = torch.cat([torch.zeros(C - 1, dtype=ids.dtype, device=ids.device), ids[:start + L]])
    W = padded.unfold(0, C, 1)[start:start + L].to(lm_logits.device)
    hl, sw = head(W)
    if noise and seed is not None:
        hl = hl + torch.stack([gumbel_at(seed, j, hl.shape[-1], hl.device) for j in range(L)])
    elif noise:
        u = torch.rand_like(hl)
        hl = hl + (-torch.log(-torch.log(u + 1e-10) + 1e-10))
    k = max(1, int(head.vocab * gamma))
    hard = torch.zeros_like(hl).scatter_(-1, hl.topk(k, dim=-1).indices, 1.0)
    soft = torch.softmax(hl / temp, dim=-1)
    mask = hard - soft.detach() + soft
    sp = torch.sigmoid(sw.clamp(-3.0, 3.0))
    hs = (sp > thr).float()
    mask = mask * (hs - sp.detach() + sp)[:, None]
    V = lm_logits.shape[-1]
    full = torch.zeros(L, V, device=lm_logits.device, dtype=mask.dtype)
    full[:, :mask.shape[-1]] = mask
    logits = lm_logits.float() + delta * full
    return torch.log_softmax(logits, -1).gather(1, ids[start + 1:start + L + 1, None].to(logits.device)).squeeze(1)


def grpo_loss(logps, advantages, lengths=None):
    """logps: list of (T_i,) token log-probs per rollout. Plain policy gradient with group advantages."""
    terms = [-(a * lp.mean()) for lp, a in zip(logps, advantages)]
    return torch.stack(terms).mean()


def group_advantages(rewards, group, eps=1e-4):
    r = torch.as_tensor(rewards, dtype=torch.float32).view(-1, group)
    a = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + eps)
    return a.view(-1)
