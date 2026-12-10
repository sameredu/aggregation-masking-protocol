"""
examples/demo_masking.py — reproduce the aggregation-masking failure mode
on synthetic data (illustrative magnitudes).

Plants two opposing task-level effects (system A better on task T1,
system B better on task T3) that cancel in the pooled contrast, then runs
the full protocol and prints the FULL-masking report.

Run:  python examples/demo_masking.py
"""
import numpy as np
import pandas as pd

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from amprotocol import run_protocol


def synth(n_subjects=82, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_subjects):
        sid = f"S{s:04d}"
        base = abs(rng.normal(8, 3))                    # subject-level error scale
        for task, (muA, muB) in {"T1_terminology": (6, 22),   # A wins
                                 "T2_conceptual": (15, 15),   # ~tie
                                 "T3_enumeration": (24, 9)}.items():  # B wins
            rows.append(dict(subject_id=sid, task_id=task,
                             err_A=max(0, rng.normal(muA, 6) + base * 0.3),
                             err_B=max(0, rng.normal(muB, 6) + base * 0.3)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = synth()
    report = run_protocol(df, alpha=0.05, n_boot=2000, seed=42)
    print(report.to_markdown())
