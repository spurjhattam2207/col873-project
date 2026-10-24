"""Toy LM: does a contrastive reward (z minus z of unbiased samples) raise watermark separation more than plain z?"""
import sys

import torch

sys.path.insert(0, ".")
sys.path.insert(0, "tests")
from src import headwm as W
from test_headwm import toy, rollout, rollout_replay


def run(seed, contrast, steps=120, lr=5e-3, delta=0.4, G=8, P=4):
    torch.manual_seed(seed)
    table, head = toy(seed=seed)
    with torch.no_grad():
        head.out.bias[-1] = 1.0
    opt = torch.optim.Adam(head.parameters(), lr=lr)

    def sep():
        head.eval()
        a = rollout(table, head, delta, B=64)
        b = rollout(table, head, 0.0, B=64)
        za = sum(W.detect(head, x.tolist())["z"] for x in a) / 64
        zb = sum(W.detect(head, x.tolist())["z"] for x in b) / 64
        return za, zb

    s0 = sep()
    for _ in range(steps):
        head.eval()
        seeds = torch.randint(0, 10**6, (G * P,)).tolist()
        with torch.no_grad():
            seqs = rollout_replay(table, head, delta, seeds)
            ref = rollout(table, head, 0.0, B=16)
        zref = sum(W.detect(head, x.tolist())["z"] for x in ref) / 16
        zs = [W.detect(head, s.tolist())["z"] for s in seqs]
        adv = W.group_advantages([z - zref if contrast else z for z in zs], G)
        head.train()
        lps = [W.biased_logprobs(table[s[:-1]], head, s, delta=delta, seed=sd) for s, sd in zip(seqs, seeds)]
        loss = W.grpo_loss(lps, adv)
        opt.zero_grad(); loss.backward(); opt.step()
    return s0, sep()


import os
for contrast in (False, True):
    for seed in range(int(os.environ.get("NS", 3))):
        (a0, b0), (a1, b1) = run(seed, contrast, steps=int(os.environ.get("ST", 120)))
        print("contrast", contrast, "seed", seed, f"z_wm {a0:.2f}->{a1:.2f}  z_plain {b0:.2f}->{b1:.2f}  sep {a0-b0:.2f}->{a1-b1:.2f}", flush=True)
