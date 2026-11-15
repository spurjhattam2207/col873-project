"""Normalised lexical units and contexts for seeding a watermark on code.

A unit's norm value does not change under formatting, comments or renaming:
identifiers become ID, numbers NUM, strings STR, and comments, docstrings and
whitespace are dropped. Keywords, operators and punctuation keep their text.
"""
from bisect import bisect_right

from pygments.lexers import PythonLexer
from pygments.token import Comment, Keyword, Literal, Name, Number, Operator, Punctuation, String, Text

_LEXER = PythonLexer()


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


def context_at(units, c, h, skip=CTX_SKIP):
    """Norm values of the last h units that end at or before c, leaving out `skip` units.

    A unit ending exactly at c is skipped: the next token may still extend it
    (`res` then `ult`), and generation only sees text[:c].
    """
    units = [u for u in units if u[2] not in skip]
    ends = [u[1] for u in units]
    k = bisect_right(ends, c)
    if k and units[k - 1][1] == c:
        k -= 1
    return tuple(u[2] for u in units[max(0, k - h):k])
