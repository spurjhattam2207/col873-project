import torch
from src import head as H, headwm as W


def toy(V=40, seed=0):
    torch.manual_seed(seed)
    table = torch.randn(V, V) * 1.5          # fake LM: next-token logits depend on the last token
    head = H.Head(V, 2, d_model=32, nhead=4, layers=2, ff=64, dropout=0.0)
    return table, head


def rollout(table, head, delta, L=40, B=16, thr=0.5):
    proc = W.HeadProcessor(head, 0.5, delta, thr)
    ids = torch.zeros(B, 1, dtype=torch.long)
    for _ in range(L):
        lg = table[ids[:, -1]].clone()
        lg = proc(ids, lg)
        nxt = torch.multinomial(torch.softmax(lg, -1), 1)
        ids = torch.cat([ids, nxt], 1)
    return ids


def test_detect_matches_processor_direction():
    table, head = toy()
    head.eval()
    with torch.no_grad():
        head.out.bias[-1] = 5.0              # switch on everywhere
        wm = rollout(table, head, delta=4.0)
        plain = rollout(table, head, delta=0.0)
    zw = [W.detect(head, r.tolist())["z"] for r in wm]
    zp = [W.detect(head, r.tolist())["z"] for r in plain]
    assert sum(zw) / len(zw) > sum(zp) / len(zp) + 3


def test_switch_off_means_nothing_scored():
    table, head = toy()
    head.eval()
    with torch.no_grad():
        head.out.bias[-1] = -5.0
    r = W.detect(head, list(range(30)))
    assert r["T"] == 0 and r["z"] == 0.0


def test_ste_gradient_reaches_head_not_lm():
    table, head = toy()
    ids = torch.randint(0, 40, (12,))
    lm = table[ids[:-1]].clone().requires_grad_(True)
    lp = W.biased_logprobs(lm, head, ids)
    lp.sum().backward()
    assert lp.shape == (11,)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters())


def rollout_replay(table, head, delta, seeds, L=30, thr=0.5):
    proc = W.HeadProcessor(head, 0.5, delta, thr, noise_seeds=seeds)
    ids = torch.zeros(len(seeds), 1, dtype=torch.long)
    for _ in range(L):
        lg = proc(ids, table[ids[:, -1]].clone())
        ids = torch.cat([ids, torch.multinomial(torch.softmax(lg, -1), 1)], 1)
    return ids


def train_toy(seed, replay=True, steps=120, lr=5e-3, delta=0.4):
    torch.manual_seed(seed)
    table, head = toy(seed=seed)
    with torch.no_grad():
        head.out.bias[-1] = 1.0              # inside the +-3 clamp, otherwise no gradient reaches the switch
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    G, P = 8, 4

    def mean_z():
        head.eval()
        r = rollout(table, head, delta, B=64)
        return sum(W.detect(head, x.tolist())["z"] for x in r) / 64

    z0 = mean_z()
    for _ in range(steps):
        head.eval()
        seeds = torch.randint(0, 10**6, (G * P,)).tolist()
        with torch.no_grad():
            seqs = rollout_replay(table, head, delta, seeds)
        adv = W.group_advantages([W.detect(head, s.tolist())["z"] for s in seqs], G)
        head.train()
        lps = [W.biased_logprobs(table[s[:-1]], head, s, delta=delta, seed=sd if replay else None)
               for s, sd in zip(seqs, seeds)]
        loss = W.grpo_loss(lps, adv)
        opt.zero_grad(); loss.backward(); opt.step()
    return z0, mean_z()


def test_grpo_with_replayed_noise_raises_z():
    """Whole loop on a toy LM: rollouts, detector reward, group advantages, STE update.
    Replaying the rollout's Gumbel noise in the training pass is what makes it reliable."""
    gains = [b - a for a, b in (train_toy(s) for s in range(3))]
    assert sum(gains) / len(gains) > 0.4, gains
    assert min(gains) > 0.0, gains


def test_start_offset_matches_full_scoring():
    table, head = toy()
    head.eval()
    ids = torch.randint(0, 40, (14,))
    full = W.biased_logprobs(table[ids[:-1]], head, ids, noise=False)
    tail = W.biased_logprobs(table[ids[:-1]][5:], head, ids, noise=False, start=5)
    assert torch.allclose(full[5:], tail, atol=1e-5)
