# Aggregation-Masking Protocol (`amprotocol`)

Reference implementation and reproduction package for the paper

> S. A. Yaghi and A. A. AbuSamra, **"Aggregation Masking in LLM Evaluation:
> A Task-Decomposed Statistical Evaluation Protocol."**

A pooled comparison of two systems can report "no significant difference"
while each system is clearly better than the other on a different task.
This package implements a protocol that detects that situation in any
paired comparison where responses are grouped by subject and labelled by
task.

## The protocol

1. **Pooled comparison** with cluster-bootstrap confidence intervals.
   Subjects are resampled, never single responses.
2. **Task-level decomposition**: a paired Wilcoxon signed-rank test per task,
   Holm-corrected across tasks by default, with a bootstrap interval of the
   task-level MAE difference.
3. **Effect sizes**: matched-pairs rank-biserial correlation (rank-sum form).
4. **Masking check**: compares the pooled verdict with the task-level
   verdicts and returns `NONE`, `PARTIAL` or `FULL`.

## Repository layout

| Path | Content | Paper |
|---|---|---|
| `amprotocol/__init__.py` | the protocol | Algorithms 1–3, Eq. (3) |
| `examples/demo_masking.py` | the failure mode on synthetic data | — |
| `examples/run_on_real_data.py` | adapter for the paired-scores file | Section 6 |
| `tests/test_protocol.py` | contract tests | — |
| `reproduce_all.py` | tables and figures | Tables 2-3, Figures 2-3 |
| `analysis_robustness.py` | student-level and robustness checks | Sections 6.2, 6.5, 7 |
| `analysis_identical_prompt.py` | identical-prompt analysis | Section 6.6 |
| `prompts/` | prompts, answer keys, generation settings | Sections 6.1, 6.6 |
| `results/paper/` | aggregate outputs reported in the paper | Section 6 |
| `synthetic/` | synthetic corpus generator | — |

## Quick start

```bash
pip install -r requirements.txt
python examples/demo_masking.py
python -m pytest tests/        # optional, needs pytest
```

Using the protocol on your own comparison:

```python
from amprotocol import run_protocol

# df: one row per response, columns subject_id, task_id, err_A, err_B
report = run_protocol(df, alpha=0.05, n_boot=10_000, seed=42)
print(report.verdict)          # "NONE", "PARTIAL" or "FULL"
print(report.to_markdown())
```

`err_A` and `err_B` are the non-negative scoring errors of the two systems
against the same reference. Pass `multiplicity=None` to disable the Holm
correction.

## Reproducing the paper

The numbers come from three scripts (seed 42, 10,000 bootstrap resamples)
that read the private evaluation files:

```bash
python reproduce_all.py --data private/Human_Tech.xlsx --out results/paper
python analysis_robustness.py --data private/Human_Tech.xlsx --out results/paper
python analysis_identical_prompt.py --data private/identical_prompt.csv --out results/paper
```

The aggregate outputs behind Tables 2 and 3, Figures 2 and 3 and Section 6.6
are in `results/paper/`. `analysis_robustness.py` writes its outputs when it is
run on the evaluation file. It also checks its numbers against those printed in the paper
(`paper_values.json`).

### Data availability

The evaluation files contain examination responses and grades of 82
students. They are not in this repository and cannot be shared, because
privacy regulations governing examination records do not permit their
release.

The complete analysis path can be executed on a synthetic file with the same
columns. Its numbers are random and are not the paper's results:

```bash
python synthetic/make_frozen_schema_corpus.py
python reproduce_all.py --data synthetic/synthetic_corpus.xlsx --out results/synthetic_run
python analysis_robustness.py --data synthetic/synthetic_corpus.xlsx --out results/synthetic_run --no-compare
```

### Reference standard

The reference scores are the grades assigned by the course instructor, who
is the first author of the paper: a single human rater. They were recorded
as part of the regular course assessment before any automated grading.

### Mapping of outputs to the paper

| Output file | Paper element |
|---|---|
| `T2_overall_metrics.csv`, `T3_cluster_bootstrap.csv`, `T4b_pooled_open_test.json` | Table 2 |
| `T4_per_question.csv` | Table 3 |
| `Fig2.png`, `Fig3.png` | Figures 2-3 |
| `T8_qwk_sensitivity.csv` | Table 2 (grade bands) |
| `R_robustness.json`, `R2_R3_task_tests.csv` | Sections 6.2 and 6.5 |
| `T12_score_concentration.csv` | Section 7 |
| `S66_identical_prompt.csv` | Section 6.6 |

## License and citation

MIT License (see `LICENSE`). Citation details are in `CITATION.cff`.
