# What CodeTracer's code does, versus what the paper says

Read from third_party/CodeTracer (public repo, TimeLovercc/CodeTracer). Line
refs are to that copy. Things marked CHECK still need a run to confirm.

## Head and watermark rule
- The "policy network" (CodeModel, src/watermark/models.py) is a 6-layer
  transformer, d_model 512, over a window of the last `context_width` raw token
  ids (2 in the shipped scripts), with a 96k-wide output layer plus one switch
  logit. About 100M parameters, most of it the embedding and output matrices.
- At inference the green list is the top gamma*|V| tokens of the head's own
  logits (coderl.py, CodeMixin._get_greenlist_ids). No key, no hashing. The
  switch (sigmoid > 0.5) decides whether a position is watermarked at all.
- Detection reruns the same head over the retokenized text and counts tokens in
  its top half, only at positions where the switch fires.

## SFT stage
- Trains the head to imitate the frozen LM: cross entropy on the true next
  token (label smoothing 0.1) plus a switch target = 1 where the LM's
  entropy >= 1.2 (sft_trainer.py compute_loss). The `alpha_distill` flag is
  accepted but compute_loss has no distillation term.
- The dataset code stores a full vocab-sized teacher logit vector for every
  distinct n-gram (sft/data.py). At 96k floats each that is the memory trap; the
  loss never uses it, so our own version keeps ids and entropy only.
- README trains on HumanEval itself (`--task_name humaneval`). The course spec
  says MBPP-train, we follow the spec. CHECK: how much of the paper's HumanEval
  result depends on seeing HumanEval in SFT.

## RL stage
- Gradient reaches the head through straight-through estimators: a hard top-k
  mask over (head logits + Gumbel noise) with the softmax gradient, and the same
  for the switch (WatermarkedModel.forward). The bias is added to the LM logits
  (delta 2.0), so the policy log-prob sees the head only through that bias.
- Memory: the full forward builds several (batch x length x 96k) float tensors
  (noise, mask, softmax, bias). On a 15 GB T4 that forces micro-batches of a few
  sequences. The paper used an A100.
- Their trainer sits on a pinned trl / deepspeed / vllm stack (requirements.txt)
  that is unlikely to install on Kaggle's image. We write a small GRPO loop of
  our own for the head only and cite theirs as the reference.

## Rollout / training noise mismatch (toy check, 21 Oct)
As far as I can read it, the rollout samples under one draw of Gumbel noise
(or none) and the training forward recomputes log-probs under a fresh draw, so
the policy gradient is taken for a different green set than the one that
produced the sample. On a toy LM (vocab 40, 5 seeds, 120 GRPO steps, reward =
detector z, tests/test_headwm.py and a throwaway diagnostic) mean z gain was:
fresh noise in the loss pass 0.19 (3 of 5 seeds up), no noise 0.35 (3 of 5),
noise replayed from the rollout 0.64 (all 5 up). Our GRPO loop replays the noise
(headwm.gumbel_at keyed by seed and position). CHECK on the real model that this
holds, and keep fresh-noise as an ablation row since it is closest to the repo.
Also: the switch is clamped to [-3, 3] before the sigmoid, so a switch logit at
or beyond +-3 gets zero gradient (we hit this initialising at exactly 3).

## Reward details
- watermark_detection_reward clips z/2 into [0, 1] (rewards.py). Every sample
  with z >= 2 gets the same reward while the detection threshold default is 4,
  and the paper text uses other saturation values. CHECK on real rollouts:
  whether the reward saturates early and stops pushing z up.
- Detection runs on code extracted from the completion and retokenized, so a
  rename or a reformat changes the 2-token contexts the head sees.

## Detector details (coderl.py, CodeDetector)
- Only n-grams whose switch exceeds `switch_threshold` are scored, so T in the
  z-score is the number of switched positions, not the number of tokens. Which
  positions are switched depends on the context alone, no key.
- Repeated n-grams are counted every time unless `ignore_repeated_ngrams` is set
  and it defaults to False. KGW's z on our cache goes from sd 1.2 to 0.9 when
  repeats are dropped, so this matters for the null. CHECK which setting the
  paper's numbers used.
- z = (green - gamma*T) / sqrt(T*gamma*(1-gamma)), the usual one-proportion form.
- A text shorter than context_width+1 tokens is marked invalid and given reward 0
  in training.

## Why the null may be off (hypothesis, to test in the audit)
Green = top half of a head trained by cross entropy to predict code. Natural
code is, by construction, mostly made of tokens a code LM ranks high, so human
code should land in the green half more than gamma of the time and z on human
code should sit above 0. A keyed random split (KGW) has no such bias: on our
cached OpenCoder generations and the canonical solutions, KGW z has mean about 0
and sd 1.0 to 1.2 (scripts/null_kgw.py, 16 Oct), and about 0.5% of samples cross
z=4 without n-gram dedupe, 0% with it. Same measurement on the trained head is
the audit still to do.

## SFT head as a detector, measured (21 Oct)
Head SFT'd on MBPP-train canonical code plus OpenCoder samples (54.6k distinct
3-grams, 118M parameters, context 2), best epoch 9 of 40 by validation loss
(scripts/sft_local.py, curve in NOTES.md). On the 10% held-out split of n-grams:
- next-token top-1 accuracy 16.5%, val CE 5.7. Weak LM, as expected from 2 tokens.
- the true next token lies in the head's top half (gamma 0.5) **98.4%** of the time.
  A calibrated green list would give 50%. So before any RL, held-out human code
  scores about 98% green wherever the switch fires, and z grows like sqrt(T): at
  T=100 switched tokens that is z of about 9.6 on ordinary code.
- the switch has held-out AUROC 0.82 against "LM entropy >= 1.2" (accuracy 0.84
  looks bad only because 85% of positions are negatives). It fires on 19% of
  positions.
- overfitting is fast: train loss 0.75 against val 1.43 by epoch 40, val loss
  minimum at epoch 9. The head memorises 3-gram to token on a small set.

Consequence: at the end of SFT the head is useless as a detector, AUROC near 0.5
against any natural code. Everything the paper's detector achieves has to come
from the RL stage pushing the green set away from the tokens a code LM already
prefers while delta pulls watermarked samples toward it. How much separation is
left on human code after RL is the question the null audit answers on the
trained head. KGW by comparison sits at 50% by construction (results/wllm_humaneval.md).


## RL head as a detector, measured (23 Oct)

See results/grpo_run1.md: after 300 GRPO steps the head gives mean z 9.6 on HumanEval human
solutions and an FPR of 100% at z > 4 (69% on MBPP). The reward z on watermarked rollouts
(4.65) matches the z of unwatermarked MBPP code, so the reward gain is calibration drift, not
watermark signal.

Correction (28 Oct): the HumanEval FPR of 100% quoted above came from scoring prompt + completion. Completion only it is 70% (step-300 head) and 65% (contrastive head); see results/grpo_run1.md.
