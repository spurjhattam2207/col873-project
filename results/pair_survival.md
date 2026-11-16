# Pair survival, HumanEval (15-16 Nov)

Share of clean scored pairs still scored after the attack.
Completion-only (entry body), distinct pairs, pooled over parsed samples.

| source | detector | black | ruff | strip | rename | combo |
| --- | --- | --- | --- | --- | --- | --- |
| human | KGW (prev token) | 0.891 | 0.891 | 0.999 | 0.711 | 0.626 |
| human | norm h=1 struct | 0.953 | 0.953 | 1.000 | 0.997 | 0.951 |
| human | norm h=1 all | 0.937 | 0.937 | 1.000 | 0.783 | 0.727 |
| base | KGW (prev token) | 0.941 | 0.941 | 0.972 | 0.750 | 0.670 |
| base | norm h=1 struct | 0.986 | 0.986 | 1.000 | 0.997 | 0.986 |
| base | norm h=1 all | 0.969 | 0.969 | 1.000 | 0.814 | 0.786 |
| kgw_2.0 | KGW (prev token) | 0.898 | 0.898 | 0.942 | 0.779 | 0.635 |
| kgw_2.0 | norm h=1 struct | 0.963 | 0.963 | 1.000 | 0.996 | 0.963 |
| kgw_2.0 | norm h=1 all | 0.952 | 0.952 | 1.000 | 0.825 | 0.783 |
