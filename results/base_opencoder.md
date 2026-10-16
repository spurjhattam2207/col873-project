# OpenCoder-1.5B-Instruct, no watermark

16 Oct, one T4, fp16 + sdpa, temperature 0.2, top_p 0.95, n=5 samples per
problem, raw completion prompt (no chat template), bigcode-harness stop words.
Tests run in a subprocess with a 10 s timeout.

| task | problems | pass@1 | syntax error rate | tok/s | peak mem |
|---|---|---|---|---|---|
| HumanEval | 164 | 66.6 | 0.24 | 117 | 10.1 GiB |
| MBPP test | 500 | 55.5 | 4.6 | 169 | 12.9 GiB |

The CodeTracer paper lists 65.42 for the base model on HumanEval, so we are
within a point and a bit, fine for a different sampling seed and n.
MBPP syntax errors look high; most are probably completions cut by max_new_tokens
(384) or by a stop word mid-statement. To check by hand before it goes in the report.

Generations and per-sample pass flags are in results/raw/opencoder_base_n5.json
(not committed, regenerate with kaggle/base_eval).
