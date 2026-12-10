"""Minimal checks of the protocol's contract. Run: python -m pytest tests/"""
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from amprotocol import (cluster_bootstrap, cluster_bootstrap_delta_mae,  # noqa: E402
                        exact_signed_rank_p, holm_correct, rank_biserial,
                        run_protocol, signed_rank_p)


def _frame(effects, n=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n):
        for task, (mu_a, mu_b) in effects.items():
            rows.append({"subject_id": f"s{s}", "task_id": task,
                         "err_A": max(0.0, rng.normal(mu_a, 5)),
                         "err_B": max(0.0, rng.normal(mu_b, 5))})
    return pd.DataFrame(rows)


def test_rank_biserial_bounds_and_sign():
    x = np.array([5.0, 6.0, 7.0, 8.0]); y = np.array([1.0, 1.0, 1.0, 1.0])
    assert rank_biserial(x, y) == 1.0
    assert rank_biserial(y, x) == -1.0
    assert rank_biserial(x, x) == 0.0


def test_holm_is_monotone_and_bounded():
    adj = holm_correct([0.01, 0.04, 0.03])
    assert np.all(adj <= 1.0) and np.all(adj >= np.array([0.01, 0.04, 0.03]))
    assert adj[0] == 0.03


def test_full_masking_detected():
    df = _frame({"T1": (5, 20), "T2": (20, 5)})
    assert run_protocol(df, n_boot=200).verdict == "FULL"


def test_no_masking_when_one_system_dominates():
    df = _frame({"T1": (5, 20), "T2": (5, 20)})
    assert run_protocol(df, n_boot=200).verdict == "NONE"


def test_fast_bootstrap_matches_generic_one():
    df = _frame({"T1": (5, 20), "T2": (20, 5)}, n=25)
    slow = cluster_bootstrap(df, lambda b: float(b.err_B.mean() - b.err_A.mean()),
                             n_boot=300)
    fast = cluster_bootstrap_delta_mae(df, n_boot=300)
    assert np.allclose([slow["ci_lo"], slow["ci_hi"]],
                       [fast["ci_lo"], fast["ci_hi"]])


def test_task_interval_is_reported():
    for t in run_protocol(_frame({"T1": (5, 20), "T2": (20, 5)}), n_boot=200).tasks:
        assert t.ci_lo < t.mae_B - t.mae_A < t.ci_hi


def test_exact_p_matches_scipy_without_ties():
    from scipy.stats import wilcoxon
    rng = np.random.default_rng(1)
    x, y = rng.normal(0.4, 1, 18), rng.normal(0, 1, 18)
    assert np.isclose(exact_signed_rank_p(x, y), wilcoxon(x, y, method="exact").pvalue)
    assert np.isclose(signed_rank_p(x, y), exact_signed_rank_p(x, y))
