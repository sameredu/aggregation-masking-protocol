# Changelog

All changes to this repository are recorded here, newest first. Revisions
requested during peer review get their own entry, with the manuscript
version they belong to.

## 1.2.0 — December 2026

- Algorithm 2 now returns the bootstrap interval of each task-level MAE
  difference; the choice between exact and approximate signed-rank p-values
  is explicit.
- `analysis_robustness.py`: the checks of Sections 6.2 (student level), 6.5
  and the score-concentration table T12.
- `analysis_identical_prompt.py`: Section 6.6.
- `prompts/`: prompts, answer keys and generation settings.
- `reproduce_all.py`: observed differences reported next to bootstrap means;
  unrounded p-values; figures as printed in the paper, at 600 dpi.
- Student-level scores are written only with `--save-paired`.
- Outputs unrelated to this paper removed; data statement updated.

## 1.1.0 — November 2026

- `amprotocol` package (Algorithms 1–3) with Holm correction applied to the
  task-level tests by default.
- `reproduce_all.py` v1.0.1: regenerates every table and figure of the
  manuscript.
- Frozen aggregate results in `results/frozen_v1/` (no student-level data).
- Synthetic corpus generator with the schema of the private evaluation file.
