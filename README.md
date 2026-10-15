# Code watermarking project (COL873)

Watermarking code from small LLMs so it still compiles and passes tests, and
survives black/ruff, renaming, comment stripping and paraphrasing.

Spec: `PROJECTS-Trustworthy_LLMs-5-7.pdf`. Models: Qwen2.5-Coder-1.5B-Instruct
and OpenCoder-1.5B-Instruct. Train on MBPP-train, evaluate on HumanEval, MBPP
test and HumanEvalPack.

Baseline is CodeTracer (Guo et al.), vendored in `third_party/CodeTracer`
(public repo, TimeLovercc/CodeTracer, copied unmodified; any changes we make
live in `src/`).

Layout:

- `src/` our code (rewards, detectors, transforms)
- `scripts/` train and eval entry points
- `configs/` run configs
- `results/` tables and plots that go in the report
- `NOTES.md` running log, newest entry last

Nothing is trained yet, see NOTES.md for where things stand.
