# Measured generation cost (T4, fp16, sdpa, HF generate)

Measured 16 Oct on one T4 of a Kaggle T4x2 session, OpenCoder-1.5B-Instruct,
HumanEval, temperature 0.2, stop strings on, prompts sorted by length.

| prompts per batch | n | sequences in flight | tok/s | avg new tokens per sample |
|---|---|---|---|---|
| 5 | 2 | 10 | 95 to 111 | ~50 |
| 16 | 5 | 80 | 169 | ~40 |

32 HumanEval problems at n=5 took 38 s of generation, so the full 164 at n=5 is
about 3 to 4 min, MBPP-test (500) maybe 10 min. This is far under the plan's
guess, because completions are short (stop words end them early) and not
because the GPU is fast. Throughput still climbs with batch size, so training
rollouts should go as wide as memory allows.

Rough GRPO cost, assuming ~150 new tokens per MBPP completion and ~170 tok/s:
8 prompts x 8 generations = 64 sequences = ~9.6k tokens = ~1 min a step before
the reward and the head's backward pass. 500 steps is about 8 h plus overhead,
so a reduced run of 200 to 300 steps fits one week's budget. To be confirmed
with the 10-step smoke run.

Qwen2.5-Coder-1.5B-Instruct does not work with the raw completion prompt: on
HumanEval it writes "\n\n" and then trips a stop word (5% pass@1 on the first
10 problems, ~13 new tokens per sample). Needs a chat-style prompt before any
Qwen number is trusted. OpenCoder is fine as is (80 to 86% on the first
10 to 32 problems).
