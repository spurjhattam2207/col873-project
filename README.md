# Code watermarking (COL873)

Watermarking code from a 1.5B model so the code still passes tests and the watermark survives black, ruff,
comment stripping, renaming and paraphrasing. Spec: `PROJECTS-Trustworthy_LLMs-5-7.pdf`.
Models: OpenCoder-1.5B-Instruct (main) and Qwen2.5-Coder-1.5B (transfer).

## What is here

- `src/kgw.py`: green/red list watermark (Kirchenbauer et al.), the baseline.
- `src/norm.py`: normalised seeding (KGW-norm). The context is the last lexical unit, not the last token, so
  formatting, comments and renaming do not change it. Detection needs only the tokenizer and the key.
- `src/keyed.py`, `src/head.py`, `src/headwm.py`: a learned head in the style of CodeTracer, and a keyed
  partition inside the head's candidates (B and B-norm).
- `src/sweet.py`: SWEET baseline (entropy-gated KGW).
- `src/transforms.py`: the attacks (black, ruff, strip, rename). `src/multilang.py`: HumanEvalPack Java and JS.
- `src/detect.py`: the detector command line.
- `scripts/`: evaluation, attack, rescoring and report scripts. `kaggle/`: the GPU kernels that produced the
  generations. `results/`: tables and figures; `results/MANIFEST.md` lists the command for each one.
- `third_party/CodeTracer`: vendored copy of the public CodeTracer repo (TimeLovercc/CodeTracer), unmodified.
  Our head follows its architecture and its straight-through idea; the stop words follow bigcode-evaluation-harness.

## Trained heads

The RL heads and the SFT head are on Hugging Face at `spurjhattam2207/col873-code-watermark-heads` (model card in `hf/README.md`, upload script `scripts/hf_upload.py`). The repository is private until the team makes it public.

## Install and test

    python -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    python -m pytest tests -q

## Detect

    python -m src.detect --method kgw-norm path/to/file.py
    python -m src.detect --method kgw --key 15485863 path/to/file.py --floor 20

Prints the number of scored pairs, the z-score and a one-sided p-value. Under 20 scored pairs it says the
sample is too short to call, because a z-score from a handful of pairs is not meaningful. The default key is the
one used in the experiments; a different key gives a null result on watermarked text.

## Reproduce

See `results/MANIFEST.md`. Raw generations and per-sample scores (`results/raw/`) are large and not tracked; the
kernels in `kaggle/` regenerate them (`python scripts/make_pkg_kernel.py <dir>`, then `kaggle kernels push`).
Tokens for Kaggle or Hugging Face are read from `~/.kaggle/` and the environment, never from the repo.

## Scoring convention

Completion only: the prompt is excluded, the signature and docstring are dropped, the first position is skipped,
repeated (context, token) pairs count once, and a sample with fewer than 20 scored pairs has z = 0. Every table
also has a floor-5 version applied to all methods alike. Intervals are bootstrap over problems.
