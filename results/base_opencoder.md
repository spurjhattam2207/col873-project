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

## 15 Nov: what the MBPP syntax errors are

Base run, MBPP test, n=5: 115 of 2500 samples fail `ast.parse` (4.6%). Read 20 by hand (seed 0), then classified all 115 with a rule (first line is prose, or the sample is 384 tokens long).

| cause | hand sample (20) | all 115 |
| --- | --- | --- |
| prose line, then the `\n```` stop word cuts at the code fence | 17 | 95 (83%) |
| truncated at max_new_tokens=384 | 1 | 12 (10%) |
| genuine syntax error | 2 | 8 (7%) |

So the high rate is mostly a prompt-format artefact: the model sometimes writes "Here is the code to solve this problem:" and opens a fence, and the stop word ends the sample before any code. It lowers MBPP pass@1 by up to about 3.5 points for every method alike, and those samples are prose when scored by a detector. Not fixed, since changing the stop list now would invalidate all cached numbers; stated as a caveat in the report.
