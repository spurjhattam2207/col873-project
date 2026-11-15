# Normalised seeding: lexer and context notes (15 Nov)

`src/norm.py` lexes with pygments and maps units to norm values (keyword, operator and punctuation text; `ID`, `NUM`, `STR`; comments, docstrings and whitespace dropped). Two departures from the plan's table, both found by testing:

- **Builtins.** A local variable named like a builtin (`sum = 0`) is a builtin token before renaming and an ordinary name after, so it would change the context. A builtin stays literal only when it is called (next token is `(`), otherwise it is `ID`. Calls to builtins are never renamed, so this is invariant.
- **Strings.** Pygments splits a string into quote and content tokens, and `ruff format` joins implicit concatenation (`'x' "y"` becomes `"xy"`). All consecutive string tokens are one `STR` unit.

**Invariance of unit sequences on real code** (entry-function bodies from the cached HumanEval runs, same sample before and after the attack):

| set | black | ruff | strip | rename | combo |
| --- | --- | --- | --- | --- | --- |
| human, 164 | 150 | 150 | 164 | 164 | 151 |
| KGW delta 2, 283 parsed | 266 | 268 | 283 | 283 | 270 |
| base, 314 parsed | 300 | 300 | 314 | 314 | 308 |

`strip` and `rename` are exactly invariant. Black and ruff change 5 to 9%: they delete redundant parentheses (15 of the 22 differences in the human set), add trailing commas when they split a line, and remove a semicolon. Skipping `( ) , ;` when building the context (they are still scored) makes black, ruff and combo 100% invariant on all three sets. That is the default (`CTX_SKIP`); `skip=()` gives the plain version for the ablation. Cost: the context no longer sees call parentheses, so `f(x)` and `f x` look alike to it.

What this does not show: invariance of the *unit sequence* is not yet invariance of the *LM token pairs* that get scored. Tokenisation can still shift after black (the plan's pair survival), which is measured next.
