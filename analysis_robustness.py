#!/usr/bin/env python3
"""
analysis_robustness.py — checks reported in Sections 6.2 (student level),
6.5 and 7 of the paper. Version 1.2.0.

    python analysis_robustness.py --data private/Human_Tech.xlsx --out results/paper

Writes aggregate numbers only:

  R1   pooled contrast at the student level (test, effect size, interval,
       sign-flip permutation)
  R2   tie-aware exact permutation p-values of the task-level tests
  R3   Holm-adjusted task-level p-values
  R4   the excluded responses under every combination of imputed scores
  R5   student-level against response-level resampling
  R6   count-based effect sizes
  T12  how often each system gives its most frequent score, per task

When the script runs on the real evaluation file it also compares its numbers
with those printed in the paper (paper_values.json) and prints any difference.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from amprotocol import (cluster_bootstrap_delta_mae, exact_signed_rank_p,
                        holm_correct, rank_biserial, signed_rank_p)
from reproduce_all import OPEN, load_scores

SEED = 42
N_BOOT = 10_000
N_FLIPS = 100_000


def open_errors(paired):
    op = paired[paired.question_id.isin(OPEN)]
    return pd.DataFrame({"subject_id": op.student_hash, "task_id": op.question_id,
                         "err_A": (op.sysA - op.human).abs(),
                         "err_B": (op.sysB - op.human).abs()})


def sign_flip_p(d, n=N_FLIPS, seed=SEED):
    """Two-sided sign-flip permutation test of mean(d) = 0."""
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    hits = 0
    for start in range(0, n, 2_000):
        m = min(2_000, n - start)
        s = rng.choice([-1.0, 1.0], size=(m, d.size))
        hits += int((np.abs((s * d).mean(axis=1)) >= obs - 1e-12).sum())
    return (hits + 1) / (n + 1)


def r1_student_level(err):
    s = err.groupby("subject_id")[["err_A", "err_B"]].mean()
    d = (s.err_A - s.err_B).to_numpy()
    boot = cluster_bootstrap_delta_mae(err, n_boot=N_BOOT, seed=SEED)
    return {"n_students": int(len(s)),
            "wilcoxon_p": signed_rank_p(s.err_A, s.err_B),
            "r_rb": rank_biserial(s.err_A, s.err_B),
            "mean_diff_A_minus_B": -boot["observed"],
            "ci_lo": -boot["ci_hi"], "ci_hi": -boot["ci_lo"],
            "sign_flip_p": sign_flip_p(d)}


def r2_r3_tasks(err):
    rows = []
    for q, s in err.groupby("task_id"):
        rows.append({"task": q, "n": len(s),
                     "wilcoxon_p": signed_rank_p(s.err_A, s.err_B),
                     "exact_p": exact_signed_rank_p(s.err_A, s.err_B),
                     "r_rb": rank_biserial(s.err_A, s.err_B)})
    t = pd.DataFrame(rows)
    t["holm_p"] = holm_correct(t.wilcoxon_p)
    return t


def r4_imputation(full, step=10):
    """Largest and smallest task-level p over all imputed System A scores."""
    grid = np.arange(0, 101, step, dtype=float)
    out = {}
    for q in OPEN:
        s = full[full.question_id == q]
        eA, eB = (s.sysA - s.human).abs().to_numpy(), (s.sysB - s.human).abs().to_numpy()
        hum = s.human.to_numpy()
        miss = np.where(np.isnan(eA))[0]
        ps = []
        for combo in itertools.product(grid, repeat=len(miss)):
            e = eA.copy()
            for k, v in zip(miss, combo):
                e[k] = abs(v - hum[k])
            ps.append(signed_rank_p(e, eB))
        out[q] = {"n_missing": int(len(miss)), "combinations": len(ps),
                  "p_min": float(min(ps)), "p_max": float(max(ps))}
    return out


def r5_resampling(err):
    student = cluster_bootstrap_delta_mae(err, n_boot=N_BOOT, seed=SEED)
    flat = err.assign(subject_id=np.arange(len(err)))
    response = cluster_bootstrap_delta_mae(flat, n_boot=N_BOOT, seed=SEED)
    keep = ("observed", "ci_lo", "ci_hi")
    return {"student_level": {k: student[k] for k in keep},
            "response_level": {k: response[k] for k in keep}}


def r6_counts(err):
    out = {}
    for q, s in err.groupby("task_id"):
        d = s.err_A - s.err_B
        up, dn = int((d > 0).sum()), int((d < 0).sum())
        out[q] = {"A_worse": up, "B_worse": dn,
                  "effect": (up - dn) / (up + dn) if up + dn else 0.0}
    return out


def t12_concentration(full):
    rows = []
    for q in OPEN:
        s = full[full.question_id == q]
        for name, col in (("System A", "sysA"), ("System B", "sysB")):
            v = s[col].dropna()
            mode = float(v.mode().iloc[0])
            rows.append({"task": q, "system": name, "n": len(v),
                         "modal_score": mode,
                         "share_pct": round(100 * float((v == mode).mean()), 1)})
    return pd.DataFrame(rows)


def compare_with_paper(found):
    paper = json.loads(Path(__file__).with_name("paper_values.json").read_text(encoding="utf-8"))
    bad = 0
    print("\nComparison with the paper:")
    for key, (value, tol) in paper.items():
        got = found[key]
        ok = abs(got - value) <= tol
        bad += not ok
        print(f"  {'ok  ' if ok else 'DIFF'} {key:<40} paper {value:<10g} here {got:.4g}")
    print("All values match." if not bad else
          f"{bad} value(s) differ: correct the paper or the script before release.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="private/Human_Tech.xlsx")
    ap.add_argument("--out", default="results/paper")
    ap.add_argument("--no-compare", action="store_true",
                    help="skip the comparison with the paper (synthetic data)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    full, paired, _ = load_scores(Path(args.data))
    err = open_errors(paired)

    res = {"R1_student_level": r1_student_level(err)}
    tasks = r2_r3_tasks(err)
    res["R4_imputation"] = r4_imputation(full)
    res["R5_resampling"] = r5_resampling(err)
    res["R6_count_effects"] = r6_counts(err)
    t12 = t12_concentration(full)

    (out / "R_robustness.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    tasks.to_csv(out / "R2_R3_task_tests.csv", index=False)
    t12.to_csv(out / "T12_score_concentration.csv", index=False)
    print(json.dumps(res, indent=2))
    print(tasks.to_string(index=False))
    print(t12.to_string(index=False))

    if not args.no_compare:
        t = tasks.set_index("task")
        c = t12.set_index(["task", "system"]).share_pct
        r1 = res["R1_student_level"]
        compare_with_paper({
            "student_wilcoxon_p": r1["wilcoxon_p"], "student_r_rb": r1["r_rb"],
            "open_mean_diff": r1["mean_diff_A_minus_B"],
            "open_ci_lo": r1["ci_lo"], "open_ci_hi": r1["ci_hi"],
            "student_sign_flip_p": r1["sign_flip_p"],
            "terminology_p": t.wilcoxon_p["CS5_Q5"],
            "comparison_p": t.wilcoxon_p["CS5_Q6"],
            "enumeration_p": t.wilcoxon_p["CS5_Q7"],
            "terminology_exact_p": t.exact_p["CS5_Q5"],
            "enumeration_exact_p": t.exact_p["CS5_Q7"],
            "terminology_holm_p": t.holm_p["CS5_Q5"],
            "enumeration_holm_p": t.holm_p["CS5_Q7"],
            "terminology_imputed_p_max": res["R4_imputation"]["CS5_Q5"]["p_max"],
            "comparison_imputed_p_min": res["R4_imputation"]["CS5_Q6"]["p_min"],
            "T12_A_terminology_pct": c["CS5_Q5", "System A"],
            "T12_B_terminology_pct": c["CS5_Q5", "System B"],
            "T12_A_comparison_pct": c["CS5_Q6", "System A"],
            "T12_B_comparison_pct": c["CS5_Q6", "System B"]})


if __name__ == "__main__":
    main()
