#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reproduce_all.py — tables and figures of

    S. A. Yaghi and A. A. AbuSamra, "Aggregation Masking in LLM Evaluation:
    A Task-Decomposed Statistical Evaluation Protocol."

Version 1.2.0. Seed 42 for every stochastic procedure.

Reads the evaluation file (not distributed; see README, "Data availability")
and writes:

  T1   dataset composition and exclusions (counts only)
  T2   pooled metrics of both systems, N = 570
  T3   Table 2: observed differences and cluster-bootstrap 95% CIs
  T4   Table 3: per-question contrasts; Figure 2 data
  T4b  pooled signed-rank test on the open-ended subset
  T8   QWK under both conventions
  Fig2, Fig3

The checks of Sections 6.2 (student level) and 6.5 are in
analysis_robustness.py; the identical-prompt analysis of Section 6.6 is in
analysis_identical_prompt.py.

Exclusion rule: the paired analysis needs both systems' scores, so open-ended
responses without a System A score are left out (4 of 574; 3 in Q5, 1 in Q6).
Primary QWK: quadratic weights, scores rounded to integers, categories = the
observed scores. Grade-band QWK is reported as a sensitivity check.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.metrics import cohen_kappa_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 9, "hatch.linewidth": .5})

# ---------------------------------------------------------------------------
# Constants (frozen)
# ---------------------------------------------------------------------------
SEED            = 42
N_BOOT          = 10_000
ROUTED          = ["CS5_Q1", "CS5_Q2", "CS5_Q3", "CS5_Q4"]   # machine-checkable items
OPEN            = ["CS5_Q5", "CS5_Q6", "CS5_Q7"]              # LLM path
GRADE_BAND_EDGES = [60, 70, 80, 90]                            # sensitivity only
FIG_DPI         = 600
Q_LABELS = {
    "CS5_Q1": "Q1 (objective)", "CS5_Q2": "Q2 (objective)",
    "CS5_Q3": "Q3 (objective)", "CS5_Q4": "Q4 (multi-select)",
    "CS5_Q5": "Q5 (open, terminology)",
    "CS5_Q6": "Q6 (open, conceptual comparison)",
    "CS5_Q7": "Q7 (open, enumeration)",
}

rng = np.random.default_rng(SEED)


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------
def qwk_int(gt, pred):
    """PRIMARY QWK: quadratic kappa on integer 0-100 scores."""
    return cohen_kappa_score(np.rint(gt).astype(int),
                             np.rint(pred).astype(int),
                             weights="quadratic")


def qwk_band(gt, pred, edges=GRADE_BAND_EDGES):
    """SENSITIVITY QWK: quadratic kappa on 5 grade bands."""
    return cohen_kappa_score(np.digitize(gt, edges),
                             np.digitize(pred, edges),
                             weights="quadratic")


def full_metrics(pred, gt):
    e = pred - gt
    return {
        "MAE":      float(np.abs(e).mean()),
        "RMSE":     float(np.sqrt((e ** 2).mean())),
        "Pearson_r": float(pearsonr(pred, gt)[0]),
        "Spearman_rho": float(spearmanr(pred, gt)[0]),
        "QWK_int":  float(qwk_int(gt, pred)),
        "QWK_band": float(qwk_band(gt, pred)),
        "Bias":     float(e.mean()),
        "Within10": float((np.abs(e) <= 10).mean() * 100),
        "Within20": float((np.abs(e) <= 20).mean() * 100),
    }


def rank_biserial(x, y):
    """Matched-pairs rank-biserial correlation (Kerby 2014):
    r_rb = (sum of ranks of positive diffs - sum of ranks of negative
    diffs) / total rank sum, computed on |d| ranks of nonzero paired
    differences d = x - y. Consistent with the Wilcoxon signed-rank test."""
    d = x - y
    d = d[d != 0]
    if len(d) == 0:
        return 0.0, 0
    ranks = pd.Series(np.abs(d)).rank().values
    total = ranks.sum()
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / total), int(len(d))


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def load_scores(data_path: Path):
    """Read the evaluation file. Returns (all responses, paired set, SHA-256)."""
    raw_bytes = data_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()

    H = pd.read_excel(data_path)
    df = pd.DataFrame({
        "record_id":   H["record_id"],
        "question_id": H["question_id"],
        "student_hash": H["student_hash"],
        "language":    H.get("language", pd.Series(["?"] * len(H))),
        "tech1":       H["tech1_score"].astype(float),
        "llama":       H["score_0_100.1"].astype(float),   # Tech2 llama3.2
        "qwen":        H["qwen25_score"].astype(float),
        "human":       H["Mark_Human_Tech"].astype(float),
    })

    # Both systems use the rule-based scorer on the machine-checkable items
    df["sysA"] = np.where(df.question_id.isin(ROUTED), df.tech1, df.llama)
    df["sysB"] = np.where(df.question_id.isin(ROUTED), df.tech1, df.qwen)

    paired = df[~(df.question_id.isin(OPEN) & df.llama.isna())].copy()

    return df, paired, sha


def load_and_freeze(data_path: Path, out: Path, save_paired: bool = False):
    """T1 — load canonical file, audit NaN, apply frozen exclusion policy."""
    df, paired, sha = load_scores(data_path)
    nan_open = df[df.question_id.isin(OPEN) & df.llama.isna()]

    audit = {
        "source_file": data_path.name,
        "sha256": sha,
        "N_total": int(len(df)),
        "students": int(df.student_hash.nunique()),
        "questions": sorted(df.question_id.unique().tolist()),
        "excluded_open_rows_missing_llama": int(len(nan_open)),
        "excluded_by_question": nan_open.question_id.value_counts().to_dict(),
        "N_paired_primary": int(len(paired)),
        "N_open_paired": int(paired.question_id.isin(OPEN).sum()),
        "qwk_primary_convention": "quadratic kappa, integer scores 0-100",
        "qwk_sensitivity_convention": f"quadratic kappa, grade bands {GRADE_BAND_EDGES}",
        "ground_truth": "Mark_Human_Tech (instructor of record, single expert rater)",
        "seed": SEED, "n_boot": N_BOOT,
    }
    (out / "T1_dataset_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    if save_paired:        # student-level scores: keep out of the repository
        paired.to_csv(out / "paired_scores_N570.csv", index=False)
    return df, paired, audit


def table_overall(paired, out):
    """T2 — overall metrics on primary paired set."""
    g = paired.human.values
    rows = {}
    for name, col in [("System A (llama3.2)", "sysA"),
                      ("System B (qwen2.5)", "sysB")]:
        rows[name] = full_metrics(paired[col].values.astype(float), g)
    t2 = pd.DataFrame(rows).T
    t2.loc["Delta (B - A)"] = t2.iloc[1] - t2.iloc[0]
    t2.round(4).to_csv(out / "T2_overall_metrics.csv")
    return t2


def cluster_bootstrap(paired, out):
    """T3 — cluster bootstrap by student for QWK/r/MAE and deltas."""
    g = paired.human.values
    A = paired.sysA.values.astype(float)
    B = paired.sysB.values.astype(float)
    students = paired.student_hash.unique()
    pos = {ix: i for i, ix in enumerate(paired.index)}
    idx_by_s = {s: np.array([pos[r] for r in paired.index[paired.student_hash == s]])
                for s in students}

    keys = ["QWK_A", "QWK_B", "dQWK", "QWKb_A", "QWKb_B", "dQWKb",
            "r_A", "r_B", "dr", "MAE_A", "MAE_B", "dMAE"]
    acc = {k: np.empty(N_BOOT) for k in keys}

    for b in range(N_BOOT):
        samp = rng.choice(students, size=len(students), replace=True)
        ii = np.concatenate([idx_by_s[s] for s in samp])
        gg, aa, bb = g[ii], A[ii], B[ii]
        qa, qb = qwk_int(gg, aa), qwk_int(gg, bb)
        qba, qbb = qwk_band(gg, aa), qwk_band(gg, bb)
        ra, rb_ = pearsonr(aa, gg)[0], pearsonr(bb, gg)[0]
        ma, mb = np.abs(aa - gg).mean(), np.abs(bb - gg).mean()
        vals = [qa, qb, qb - qa, qba, qbb, qbb - qba,
                ra, rb_, rb_ - ra, ma, mb, mb - ma]
        for k, v in zip(keys, vals):
            acc[k][b] = v

    obs = {"QWK_A": qwk_int(g, A), "QWK_B": qwk_int(g, B),
           "QWKb_A": qwk_band(g, A), "QWKb_B": qwk_band(g, B),
           "r_A": pearsonr(A, g)[0], "r_B": pearsonr(B, g)[0],
           "MAE_A": np.abs(A - g).mean(), "MAE_B": np.abs(B - g).mean()}
    for s_, short in (("QWK", "dQWK"), ("QWKb", "dQWKb"), ("r", "dr"), ("MAE", "dMAE")):
        obs[short] = obs[s_ + "_B"] - obs[s_ + "_A"]
    rows = []
    for k in keys:
        v = acc[k]
        lo, hi = np.percentile(v, [2.5, 97.5])
        rows.append({"stat": k, "observed": obs[k], "boot_mean": v.mean(), "ci_lo": lo, "ci_hi": hi,
                     "significant": bool(k.startswith("d") and (lo > 0 or hi < 0))})
    t3 = pd.DataFrame(rows).round(4)
    t3.to_csv(out / "T3_cluster_bootstrap.csv", index=False)
    return t3, acc


def per_question(paired, out):
    """T4 — per-question metrics, paired Wilcoxon, effect sizes, CIs."""
    rows, dr_ci = [], {}
    for q in sorted(paired.question_id.unique()):
        s = paired[paired.question_id == q]
        gg = s.human.values
        aa = s.sysA.values.astype(float)
        bb = s.sysB.values.astype(float)
        ea, eb = np.abs(aa - gg), np.abs(bb - gg)
        row = {"question": q, "label": Q_LABELS.get(q, q), "n": len(s),
               "MAE_A": ea.mean(), "MAE_B": eb.mean(),
               "QWK_A": qwk_int(gg, aa), "QWK_B": qwk_int(gg, bb)}
        if np.std(aa) > 0 and np.std(bb) > 0:
            row["r_A"] = pearsonr(aa, gg)[0]
            row["r_B"] = pearsonr(bb, gg)[0]
        else:
            row["r_A"] = row["r_B"] = np.nan
        if q in OPEN:
            try:
                _, p = wilcoxon(ea, eb)
            except ValueError:
                p = np.nan
            rb_, nz = rank_biserial(ea, eb)
            row.update({"wilcoxon_p": p, "rank_biserial": rb_, "n_nonzero": nz})
            # one row per student within a task, so resampling rows = resampling students
            drs = []
            for _ in range(N_BOOT):
                ii = rng.integers(0, len(s), len(s))
                a2, b2, g2 = aa[ii], bb[ii], gg[ii]
                if np.std(a2) > 0 and np.std(b2) > 0 and np.std(g2) > 0:
                    drs.append(pearsonr(b2, g2)[0] - pearsonr(a2, g2)[0])
            drs = np.array(drs)
            lo, hi = np.percentile(drs, [2.5, 97.5])
            dr_ci[q] = (drs.mean(), lo, hi)
            row.update({"dr_mean": drs.mean(), "dr_lo": lo, "dr_hi": hi})
        rows.append(row)
    t4 = pd.DataFrame(rows)
    num = [c for c in t4.columns if c not in ("question", "label", "wilcoxon_p")]
    t4[num] = t4[num].round(4)          # p-values are kept unrounded
    t4.to_csv(out / "T4_per_question.csv", index=False)

    # pooled open-subset test
    op = paired[paired.question_id.isin(OPEN)]
    gg, aa, bb = op.human.values, op.sysA.values.astype(float), op.sysB.values.astype(float)
    ea, eb = np.abs(aa - gg), np.abs(bb - gg)
    W, p = wilcoxon(ea, eb)
    rb_, nz = rank_biserial(ea, eb)
    pooled = {"n": int(len(op)), "wilcoxon_W": float(W), "p": float(p),
              "rank_biserial": rb_, "n_nonzero": nz,
              "MAE_A": float(ea.mean()), "MAE_B": float(eb.mean())}
    (out / "T4b_pooled_open_test.json").write_text(json.dumps(pooled, indent=2))
    return t4, pooled, dr_ci


def qwk_sensitivity(paired, out):
    """T8 — QWK under both conventions, both systems."""
    g = paired.human.values
    rows = []
    for name, col in [("System A", "sysA"), ("System B", "sysB")]:
        s = paired[col].values.astype(float)
        rows.append({"system": name,
                     "QWK_integer_0_100 (PRIMARY)": qwk_int(g, s),
                     "QWK_grade_bands (sensitivity)": qwk_band(g, s)})
    t8 = pd.DataFrame(rows).round(4)
    t8.to_csv(out / "T8_qwk_sensitivity.csv", index=False)
    return t8


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_forest(dr_ci, out):
    """Figure 2 — task-level difference in Pearson r (B - A)."""
    labels = {"CS5_Q5": "Q5 (terminology)",
              "CS5_Q6": "Q6 (conceptual\ncomparison)",
              "CS5_Q7": "Q7 (enumeration)"}
    qs = [q for q in OPEN if q in dr_ci]
    fig, ax = plt.subplots(figsize=(6.46, 2.83))
    fig.subplots_adjust(left=.24, bottom=.2, right=.76, top=.95)
    for k, q in enumerate(qs):
        y = len(qs) - 1 - k
        m, lo, hi = dr_ci[q]
        sig = lo > 0 or hi < 0
        c = "#166534" if sig else "#475569"
        ax.plot([lo, hi], [y, y], color=c, lw=1.8)
        for v in (lo, hi):
            ax.plot([v, v], [y - .07, y + .07], color=c, lw=1.8)
        ax.plot(m, y, "o", ms=7, mec=c, mew=1.6, mfc=c if sig else "white")
        ax.text(1.04, y, f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]".replace("-", "\u2212"),
                transform=ax.get_yaxis_transform(), va="center", fontsize=8)
    ax.axvline(0, color="k", ls="--", lw=.9)
    ax.set_yticks(range(len(qs)))
    ax.set_yticklabels([labels[q] for q in reversed(qs)])
    ax.set_ylim(-.5, len(qs) - .5)
    ax.set_xlabel("\u0394r (System B \u2212 System A), bootstrap 95% CI")
    fig.savefig(out / "Fig2.png", dpi=FIG_DPI)
    plt.close(fig)


def fig_error_dist(paired, out):
    """Figure 3 — signed error distributions per open-ended task."""
    fig, axes = plt.subplots(1, 3, figsize=(6.46, 2.5), sharey=True)
    fig.subplots_adjust(left=.075, bottom=.185, right=.99, top=.83, wspace=.07)
    for ax, q, letter in zip(axes, OPEN, "abc"):
        s = paired[paired.question_id == q]
        for col, fc, ec, hatch in (("sysA", "#8FB0D9", "#1E3A6E", None),
                                   ("sysB", "#F2B66D", "#8A4B08", "////")):
            e = s[col].values.astype(float) - s.human.values
            ax.hist(e, bins=15, facecolor=fc, edgecolor=ec, lw=.6, alpha=.6,
                    hatch=hatch)
        ax.axvline(0, color="k", lw=.9)
        ax.text(0, 1.04, letter, transform=ax.transAxes, fontweight="bold",
                fontsize=11)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Number of responses")
    axes[1].set_xlabel("Signed error (system score \u2212 instructor grade)")
    fig.legend(handles=[Patch(fc="#8FB0D9", ec="#1E3A6E", lw=.6, alpha=.6,
                              label="System A (llama3.2)"),
                        Patch(fc="#F2B66D", ec="#8A4B08", lw=.6, alpha=.6,
                              hatch="////", label="System B (qwen2.5)")],
               loc="upper center", ncol=2, frameon=False, fontsize=8,
               bbox_to_anchor=(.53, 1.01))
    fig.savefig(out / "Fig3.png", dpi=FIG_DPI)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def write_report(out, audit, t2, t3, t4, pooled, t8):
    L = []
    L.append("# Results (reproduce_all.py v1.2.0)\n")
    L.append(f"Source file SHA-256: `{audit['sha256'][:16]}…`")
    L.append(f"Seed={audit['seed']}, bootstrap B={audit['n_boot']:,}\n")
    L.append("## T1 — Dataset & exclusion policy")
    L.append(f"- Total responses: {audit['N_total']} ({audit['students']} students × 7 questions)")
    L.append(f"- Excluded (missing llama score on open items): "
             f"{audit['excluded_open_rows_missing_llama']} — {audit['excluded_by_question']}")
    L.append(f"- **Primary paired set: N={audit['N_paired_primary']}** "
             f"(open subset n={audit['N_open_paired']})")
    L.append(f"- Ground truth: {audit['ground_truth']}")
    L.append(f"- QWK primary convention: {audit['qwk_primary_convention']}\n")
    L.append("## T2 — Overall metrics (paired N=570)\n")
    L.append(t2.round(4).to_markdown())
    L.append("\n## T3 — Cluster bootstrap (by student), 95% CIs\n")
    L.append(t3.to_markdown(index=False))
    L.append("\n## T4 — Per-question breakdown\n")
    L.append(t4.to_markdown(index=False))
    L.append(f"\n**Pooled open-subset paired Wilcoxon (n={pooled['n']}):** "
             f"W={pooled['wilcoxon_W']:.0f}, p={pooled['p']:.4f}, "
             f"rank-biserial={pooled['rank_biserial']:+.3f} → "
             f"{'significant' if pooled['p'] < 0.05 else 'NOT significant'} "
             f"\n")
    L.append("\n## T8 — QWK sensitivity\n")
    L.append(t8.to_markdown(index=False))
    L.append("\n## Figures\n- Fig2.png\n- Fig3.png\n")
    (out / "RESULTS.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="private/Human_Tech.xlsx")
    ap.add_argument("--out", default="results/frozen_v1")
    ap.add_argument("--save-paired", action="store_true",
                    help="also write the student-level paired scores (private)")
    args = ap.parse_args()

    data_path = Path(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not data_path.exists():
        sys.exit(f"[ERROR] canonical data file not found: {data_path}")

    print(f"[1/6] Loading & freezing dataset: {data_path}")
    df, paired, audit = load_and_freeze(data_path, out, args.save_paired)
    print(f"      N_total={audit['N_total']}  ->  N_paired={audit['N_paired_primary']} "
          f"(excluded {audit['excluded_open_rows_missing_llama']})")

    print("[2/6] T2 overall metrics"); t2 = table_overall(paired, out)
    print(f"[3/6] T3 cluster bootstrap (B={N_BOOT:,}) — this takes a few minutes")
    t3, _ = cluster_bootstrap(paired, out)
    print("[4/6] T4/T5 per-question tests"); t4, pooled, dr_ci = per_question(paired, out)
    print("[5/6] T8 QWK sensitivity"); t8 = qwk_sensitivity(paired, out)
    print("[6/6] Figures + report")
    fig_forest(dr_ci, out); fig_error_dist(paired, out)
    write_report(out, audit, t2, t3, t4, pooled, t8)
    print(f"\nDone. All outputs in: {out}/")
    print("Key headline numbers:")
    print(t2.round(4).to_string())


if __name__ == "__main__":
    main()
