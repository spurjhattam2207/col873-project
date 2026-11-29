# Code watermarking (COL873)

Watermarking code from a 1.5B model so the code still passes tests and the watermark survives black, ruff,
comment stripping, renaming and paraphrasing. Spec: `PROJECTS-Trustworthy_LLMs-5-7.pdf`.
Models: [OpenCoder-1.5B-Instruct](https://huggingface.co/infly/OpenCoder-1.5B-Instruct) (main),
[Qwen2.5-Coder-1.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B) and
[Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) (transfer).

The report is [`report/main.pdf`](report/main.pdf) (build: `cd report && tectonic main.tex`). The first
version of the report is tagged `v1-original-report`.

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

## Extensions

`ext/` holds the experiments added after the first report, `results_ext/` their tables, figures and compressed raw
outputs. [`results_ext/MANIFEST_EXT.md`](results_ext/MANIFEST_EXT.md) gives the command for each output and
[`results_ext/SUMMARY.md`](results_ext/SUMMARY.md) the numbers.

- Pooled (author-level) detection: `ext/m2.py`, with a key-permutation null over 200 random keys in
  `ext/m2_keys.py` and the same test on paraphrased sets in `ext/para_keys.py`.
- Model-aware detector: `ext/cv_fwd.py` stores the generator's top-64 next-token probabilities, `ext/cv_eval.py`
  scores z_cv = sum(x - G) / sqrt(sum G(1 - G)), where G is the expected green mass at each position. It needs the
  generator's weights and the function header; under a random key it stays calibrated whatever G is.
  `ext/cv_select.py` uses it for best-of-k selection.
- Exact binomial p-values (`ext/exact_p.py`), selection on unwatermarked samples (`ext/sel0.py`), held-out
  mechanical attacks (`ext/c2_*.py`), entropy-weighted detection (`ext/m1_*.py`), Qwen2.5-Coder-Instruct with the
  chat template (`ext/c1_*.py`, kernels in `ext/kaggle/`).

## Trained heads

The RL heads and the SFT head are on Hugging Face at
[`spurjhattam2207/col873-code-watermark-heads`](https://huggingface.co/spurjhattam2207/col873-code-watermark-heads) (model card in `hf/README.md`, upload script `scripts/hf_upload.py`). The repository is private until the team makes it public.

## Install and test

    python -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt -r ext/requirements_ext.txt
    python -m pytest -q

`pytest.ini` limits collection to `tests/` and `ext/tests/` (54 tests); the vendored CodeTracer tests need extra
packages and are not run.

## Detect

    python -m src.detect --method kgw-norm path/to/file.py
    python -m src.detect --method kgw --key 15485863 path/to/file.py --floor 20

Prints the number of scored pairs, the z-score and a one-sided p-value. Under 20 scored pairs it says the
sample is too short to call, because a z-score from a handful of pairs is not meaningful. The default key is the
one used in the experiments; a different key gives a null result on watermarked text.

## Reproduce

See `results/MANIFEST.md` and `results_ext/MANIFEST_EXT.md`. Raw generations and per-sample scores (`results/raw/`) are large and not tracked; the
kernels in `kaggle/` regenerate them (`python scripts/make_pkg_kernel.py <dir>`, then `kaggle kernels push`).
Tokens for Kaggle or Hugging Face are read from `~/.kaggle/` and the environment, never from the repo.

## Scoring convention

Completion only: the prompt is excluded, the signature and docstring are dropped, the first position is skipped,
repeated (context, token) pairs count once, and a sample with fewer than 20 scored pairs has z = 0. Every table
also has a floor-5 version applied to all methods alike. Intervals are bootstrap over problems.
