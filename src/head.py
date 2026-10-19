"""Watermark head and its SFT loss.

The architecture is CodeTracer's CodeModel (Guo et al., TimeLovercc/CodeTracer,
src/watermark/models.py), reimplemented here. One change: the output layer is
applied to the last position only, since that is the only one the watermark
reads, so no (window x vocab) tensor gets built.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):
    def __init__(self, vocab, context_width=2, d_model=512, nhead=8, layers=6, ff=2048, dropout=0.2):
        super().__init__()
        self.vocab, self.C = vocab, context_width
        self.wte = nn.Embedding(vocab, d_model)
        self.wpe = nn.Embedding(context_width, d_model)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, nhead, ff, dropout, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, vocab + 1)  # last column is the switch logit
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.kaiming_normal_(m.weight, a=0.01, mode="fan_in", nonlinearity="leaky_relu")
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, window):
        """window: (N, C) previous token ids. Returns logits (N, V), switch (N,)."""
        pos = torch.arange(window.shape[1], device=window.device)
        h = self.drop(self.wte(window) + self.wpe(pos))
        h = self.ln(self.tf(h))[:, -1]
        o = self.out(h)
        return o[:, :-1], o[:, -1]


def sft_loss(logits, switch, target, entropy, thr=1.2, w_ce=0.2, w_sw=0.2):
    """Cross entropy to the true next token plus a switch that tracks LM entropy >= thr."""
    ce = F.cross_entropy(logits, target, label_smoothing=0.1)
    tgt = (entropy >= thr).float()
    wt = 1.0 + tgt  # minority (high entropy) class counts double, as upstream
    sw = F.binary_cross_entropy_with_logits(switch, tgt, weight=wt)
    return w_ce * ce + w_sw * sw, ce.detach(), sw.detach()


def build_examples(records, C, dedupe=True):
    """records: [{'ids': [...], 'ent': [...]}], ent[j] is the LM entropy when predicting ids[j].
    Returns tensors window (N, C), target (N,), entropy (N,)."""
    seen, W, T, E = set(), [], [], []
    for r in records:
        ids, ent = r["ids"], r["ent"]
        for j in range(C, len(ids)):
            key = (tuple(ids[j - C:j]), ids[j])
            if dedupe:
                if key in seen:
                    continue
                seen.add(key)
            W.append(ids[j - C:j]); T.append(ids[j]); E.append(ent[j])
    return (torch.tensor(W, dtype=torch.long), torch.tensor(T, dtype=torch.long),
            torch.tensor(E, dtype=torch.float32))


def train_sft(head, W, T, E, epochs, bs=512, lr=2e-4, device="cpu", val_frac=0.1, seed=0, log=print):
    g = torch.Generator().manual_seed(seed)
    n = len(T)
    perm = torch.randperm(n, generator=g)
    nv = max(1, int(n * val_frac))
    vi, ti = perm[:nv], perm[nv:]
    head.to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
    hist = []
    for ep in range(epochs):
        head.train()
        p = ti[torch.randperm(len(ti), generator=g)]
        tl = 0.0
        for b in range(0, len(p), bs):
            ix = p[b:b + bs]
            lg, sw = head(W[ix].to(device))
            loss, ce, sws = sft_loss(lg, sw, T[ix].to(device), E[ix].to(device))
            opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item() * len(ix)
        head.eval()
        with torch.no_grad():
            lg, sw = head(W[vi].to(device))
            vl, ce, sws = sft_loss(lg, sw, T[vi].to(device), E[vi].to(device))
            top1 = (lg.argmax(-1).cpu() == T[vi]).float().mean().item()
            sw_acc = ((sw.cpu() > 0) == (E[vi] >= 1.2)).float().mean().item()
        hist.append(dict(epoch=ep, train=tl / len(ti), val=vl.item(), val_ce=ce.item(), top1=top1, switch_acc=sw_acc))
        log(hist[-1])
    return hist
