---
license: other
base_model: infly/OpenCoder-1.5B-Instruct
tags:
- code
- watermark
- reinforcement-learning
---

# Watermark heads for code generation (COL873 project)

Small heads (118M parameters, 2-token context transformer that outputs token logits and a switch logit) used to decide
where and how to bias a code model's sampling for watermarking. They are companions to the course submission
(code in `src/`, results in `results/`); they are not general-purpose models.

All heads work with the tokenizer and the output vocabulary of `infly/OpenCoder-1.5B-Instruct` (96640 logits).

## Files

| path | what it is |
| --- | --- |
| `sft/head_sft.pt` | SFT head: trained to predict the next token and to track high language-model entropy; the starting point of every RL run |
| `idea_a_seed1/head_200.pt`, `idea_a_seed2/head_200.pt` | B-norm policy (idea A): the head picks where to bias and the top-m candidates, the keyed lexical rule picks green; reward = pass + attack-aware z; 200 GRPO steps, two seeds |
| `idea_c/head_200.pt` | the same policy with the test-based pass term replaced by a static ladder (parses, ruff F-class errors); 200 steps |
| `codetracer_style/head_100.pt`, `codetracer_style/head_500.pt` | CodeTracer-style head (the head chooses green) after 100 and 500 GRPO steps, the budget test |

## Load

```python
import torch
from src.head import Head          # from the course submission
sd = torch.load("head_200.pt", map_location="cpu")
sd = sd.get("head", sd)
head = Head(sd["wte.weight"].shape[0], 2)
head.load_state_dict(sd)
head.eval()
```

## Results (HumanEval, OpenCoder-1.5B-Instruct, two samples per problem; from `results/rl_eval.md`)

| head | pass@1 | AUROC (own detector) | human false positive rate (z > 4) |
| --- | --- | --- | --- |
| SFT head, switch forced on | 58.8 | 0.622 | 0.000 |
| idea A seed 1, 200 steps | 67.4 | 0.615 | 0.000 |
| idea A seed 2, 200 steps | 64.6 | 0.585 | 0.000 |
| idea C, 200 steps | 61.3 | 0.608 | 0.000 |
| CodeTracer-style, 100 steps | 66.5 | 0.538 | 0.354 |
| CodeTracer-style, 500 steps | 65.5 | 0.499 | 0.829 |

Base model pass@1 is 67.0. The CodeTracer-style head gets worse with more training: it learns to call language-model text
green, so human code is flagged. The B-norm heads cannot do that because the key, not the head, decides green.

## Limitations

HumanEval only (164 problems), one or two training seeds, short RL runs (250 to 500 steps of 4 prompts times 8 rollouts).
Detection with these heads is modest (AUROC about 0.6 alone) and no method in the submission survives an LLM paraphrase.
The heads were trained on MBPP-train and on entropies of OpenCoder-1.5B-Instruct; check those licenses before reuse.
