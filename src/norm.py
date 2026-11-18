"""Normalised lexical units and contexts for seeding a watermark on code.

A unit's norm value does not change under formatting, comments or renaming:
identifiers become ID, numbers NUM, strings STR, and comments, docstrings and
whitespace are dropped. Keywords, operators and punctuation keep their text.
"""
import hashlib
from bisect import bisect_right

import numpy as np

from pygments.lexers import JavaLexer, JavascriptLexer, PythonLexer
from pygments.token import Comment, Keyword, Literal, Name, Number, Operator, Punctuation, String, Text

_LEXER = PythonLexer()


def use_lang(name):
    """Switch the lexer (python, java, javascript). Build a new NormVocab afterwards: its struct table depends on it."""
    global _LEXER
    _LEXER = {"python": PythonLexer, "java": JavaLexer, "javascript": JavascriptLexer}[name]()


def _is_call(toks, i):
    """True if the next non-space token after toks[i] is an opening parenthesis."""
    for _, t, v in toks[i + 1:]:
        if t in Text or not v.strip():
            continue
        return v == "("
    return False


def lex_units(text):
    """List of (start, end, norm). Works on incomplete code, which `tokenize` does not."""
    toks = list(_LEXER.get_tokens_unprocessed(text))
    units = []
    for i, (s, t, v) in enumerate(toks):
        e = s + len(v)
        if t in Comment or t is String.Doc or t in Text or not v.strip():
            continue
        if t in String:
            if units and units[-1][2] == "STR":
                # quotes and content arrive as separate tokens, and ruff joins implicit concatenation ("a" 'b')
                units[-1] = (units[-1][0], e, "STR")
            else:
                units.append((s, e, "STR"))
        elif t in Number:
            units.append((s, e, "NUM"))
        elif t in Keyword or t in Operator or t in Punctuation or t is Name.Builtin.Pseudo:
            units.append((s, e, v))
        elif t is Name.Builtin:
            # a local named like a builtin (sum = 0) is an ID after renaming, so only a called builtin stays literal
            units.append((s, e, v if _is_call(toks, i) else "ID"))
        elif t in Name:
            units.append((s, e, "ID"))
    return units


# black and ruff delete redundant parentheses, add trailing commas and drop semicolons; with these skipped,
# unit sequences matched on 100% of 164 human and 597 model HumanEval samples (vs 92 to 95% without)
CTX_SKIP = frozenset("(),;")


def context_at(units, c, h, skip=CTX_SKIP, closed=False):
    """Norm values of the last h units that end at or before c, leaving out `skip` units.

    `closed` says the next token starts with whitespace, so the last unit cannot grow and is kept.

    Unless `closed`, a unit ending exactly at c is skipped: the next token may still extend it
    (`res` then `ult`), and generation only sees text[:c].
    """
    units = [u for u in units if u[2] not in skip]
    ends = [u[1] for u in units]
    k = bisect_right(ends, c)
    if k and units[k - 1][1] == c and not closed:
        k -= 1
    return tuple(u[2] for u in units[max(0, k - h):k])


# ---- keyed green rule over token classes ----

STRUCT_BAD = {"ID", "NUM", "STR"}
M64 = (1 << 64) - 1
_GOLD, _C1, _C2 = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB


def ctx_seed(key, ctx):
    return int.from_bytes(hashlib.blake2b(f"{key}|{chr(31).join(ctx)}".encode(), digest_size=8).digest(), "big")


def class_u(seed, cid):
    """Uniform in [0, 1) for one class under one context seed (splitmix64 finaliser)."""
    z = (seed + cid * _GOLD) & M64
    z = ((z ^ (z >> 30)) * _C1) & M64
    z = ((z ^ (z >> 27)) * _C2) & M64
    return ((z ^ (z >> 31)) >> 11) / float(1 << 53)


def class_u_vec(seed, n):
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(n, dtype=np.uint64) * np.uint64(_GOLD)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(_C1)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(_C2)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) / float(1 << 53)


class NormVocab:
    """Per-token facts: decoded text, leading whitespace, class id (0 = whitespace only, never green)."""

    def __init__(self, tok):
        self.dec = [tok.decode([i]) for i in range(len(tok))]
        self.lead_ws = np.array([d[:1].isspace() for d in self.dec])
        names = {}
        self.cid = np.array([names.setdefault(d.strip(), len(names) + 1) if d.strip() else 0 for d in self.dec])
        self.n_classes = len(names) + 1
        self.struct = np.array([bool(d.strip()) and (u := lex_units(d.strip())) != [] and
                                all(x[2] not in STRUCT_BAD for x in u) for d in self.dec])

    def pieces(self, ids):
        """Decoded text and the character start of each token."""
        offs, n = [], 0
        for t in ids:
            offs.append(n)
            n += len(self.dec[t])
        return "".join(self.dec[t] for t in ids), offs

    def green_mask(self, key, ctx, gamma, closed, size=None):
        """Boolean mask over the vocabulary: class draw below gamma, tokens of the given whitespace group only."""
        u = class_u_vec(ctx_seed(key, ctx), self.n_classes)
        g = (u[self.cid] < gamma) & (self.cid > 0) & (self.lead_ws == closed)
        return g if size is None or size == len(g) else np.pad(g, (0, max(0, size - len(g))))[:size]


def eligible(units, s, e, variant="struct"):
    """Does the character span [s, e) cover at least one unit, and (variant struct) only structural ones?"""
    ends = [u[1] for u in units]
    k, over = bisect_right(ends, s), []
    while k < len(units) and units[k][0] < e:
        over.append(units[k][2])
        k += 1
    return bool(over) and (variant == "all" or not STRUCT_BAD.intersection(over))


def scored_pairs(vocab, ids, h=1, variant="struct", dedupe=True):
    """Distinct (context, class id) pairs a detector would score in this text, in order."""
    text, offs = vocab.pieces(ids)
    units = lex_units(text)
    out, seen = [], set()
    for t, s in zip(ids, offs):
        cid = int(vocab.cid[t])
        if cid == 0 or not eligible(units, s, s + len(vocab.dec[t]), variant):
            continue
        ctx = context_at(units, s, h, closed=bool(vocab.lead_ws[t]))
        if len(ctx) < h or (dedupe and (ctx, cid) in seen):
            continue
        seen.add((ctx, cid))
        out.append((ctx, cid))
    return out


def detect_norm(vocab, ids, h=1, gamma=0.5, key=15485863, variant="struct", dedupe=True):
    """One-proportion z over distinct (context, class) pairs. Needs only the tokenizer vocabulary and the key."""
    pairs = scored_pairs(vocab, ids, h, variant, dedupe)
    n = len(pairs)
    g = sum(class_u(ctx_seed(key, c), cid) < gamma for c, cid in pairs)
    z = (g - gamma * n) / (n * gamma * (1 - gamma)) ** 0.5 if n else float("nan")
    return dict(green=g, n=n, z=z)


def context_agreement(vocab, ids, h=1, variant="struct"):
    """(agree, total) over eligible positions: context from lexing text[:c] (generation) against the whole text (detection)."""
    text, offs = vocab.pieces(ids)
    units = lex_units(text)
    agree = total = 0
    for i, (t, s) in enumerate(zip(ids, offs)):
        if vocab.cid[t] == 0 or not eligible(units, s, s + len(vocab.dec[t]), variant):
            continue
        closed = bool(vocab.lead_ws[t])
        det = context_at(units, s, h, closed=closed)
        if len(det) < h:
            continue
        gen = context_at(lex_units(text[:s]), s, h, closed=closed)
        total += 1
        agree += gen == det
    return agree, total


class NormProcessor:
    """KGW-norm: add delta to the green tokens, where green comes from the keyed draw on the lexical context.

    Lexes the completion generated so far (prompt excluded, same as detection) and picks the mask for each
    whitespace group: tokens that start with whitespace see the last unit as closed, the others do not.
    """

    def __init__(self, vocab, prompt_len, h=1, gamma=0.5, delta=2.0, key=15485863, struct_only=False):
        self.v, self.prompt_len, self.h, self.gamma, self.delta, self.key = vocab, prompt_len, h, gamma, delta, key
        self.struct_only, self.cache = struct_only, {}

    def mask(self, ctx, closed, size):
        k = (ctx, closed, size)
        if k not in self.cache:
            m = self.v.green_mask(self.key, ctx, self.gamma, closed, size)
            if self.struct_only:
                m = m & np.pad(self.v.struct, (0, max(0, size - len(self.v.struct))))[:size]
            self.cache[k] = m
        return self.cache[k]

    def __call__(self, input_ids, scores):
        import torch
        for b in range(input_ids.shape[0]):
            text, _ = self.v.pieces(input_ids[b, self.prompt_len:].tolist())
            units = lex_units(text)
            for closed in (True, False):
                ctx = context_at(units, len(text), self.h, closed=closed)
                if len(ctx) >= self.h:
                    scores[b] += self.delta * torch.from_numpy(self.mask(ctx, closed, scores.shape[1])).to(scores.device, scores.dtype)
        return scores
