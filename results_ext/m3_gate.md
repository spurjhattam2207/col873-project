# M3 gate: semantic-signature stability (UniXcoder, b = 16 hyperplanes)

Fixed in advance: proceed only if (b) candidate-vs-own-paraphrase flip rate divided by (a) candidate-vs-candidate (same problem) flip rate is below 0.5. Embeddings: mean-pooled body of the entry function, L2-normalised, not centered. Rates averaged over 20 random keys; chance level for a bit is 0.5.

| cell | (a) candidate vs candidate | (b) candidate vs paraphrase A | ratio (b)/(a) | pairs (a) / (b) | centered variant (a), (b), ratio (not used for the gate) |
| --- | --- | --- | --- | --- | --- |
| kgw_d3.0 | 0.101 | 0.233 | 2.30 | 1250 / 659 | 0.120, 0.273, 2.28 |
| knorm_d3.0 | 0.090 | 0.224 | 2.50 | 1525 / 775 | 0.106, 0.261, 2.46 |

Gate (FAILED): ratio threshold 0.5; ratios kgw_d3.0 2.30, knorm_d3.0 2.50.
