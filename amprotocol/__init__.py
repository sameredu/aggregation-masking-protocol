"""
amprotocol — Task-Decomposed Statistical Evaluation Protocol for paired
LLM comparisons (Algorithms 1-3 of the paper).

Detects AGGREGATION MASKING: heterogeneous, task-specific performance
effects that are individually large and significant but cancel under
pooling, so the aggregate comparison falsely reports equivalence.

Minimal input contract (long format, one row per response):
    subject_id | task_id | err_A | err_B
where err_X is the scoring error of system X against the reference
standard (any nonnegative loss; absolute error in the paper).

Typical use:
    from amprotocol import run_protocol
    report = run_protocol(df, alpha=0.05, n_boot=10_000, seed=42)
    print(report.verdict)          # NONE / PARTIAL / FULL masking
    print(report.to_markdown())
"""
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

__version__ = "1.2.0"


# ---------------------------------------------------------------------------
# Effect size (matched-pairs rank-biserial, Kerby 2014 — rank-sum form)
# ---------------------------------------------------------------------------
def rank_biserial(x: np.ndarray, y: np.ndarray) -> float:
    """r_rb = (R+ - R-) / (R+ + R-) over ranks of |d| for nonzero d = x - y.

    Consistent with the Wilcoxon signed-rank statistic. Positive values
    mean x tends to exceed y (i.e., system B has the smaller errors when
    called as rank_biserial(err_A, err_B))."""
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    ranks = pd.Series(np.abs(d)).rank().values
    total = ranks.sum()
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / total)


def exact_signed_rank_p(x: np.ndarray, y: np.ndarray) -> float:
    """Exact two-sided signed-rank p-value; ties in |d| get mid-ranks.

    Convolves the null distribution of R+ over all 2^n sign assignments;
    ranks are doubled so that mid-ranks are integers."""
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[d != 0]
    if d.size == 0:
        return 1.0
    r2 = np.rint(pd.Series(np.abs(d)).rank().to_numpy() * 2).astype(int)
    total = int(r2.sum())
    pmf = np.zeros(total + 1)
    pmf[0] = 1.0
    for r in r2:
        new = pmf * 0.5
        new[r:] += pmf[:total + 1 - r] * 0.5
        pmf = new
    pos = int(r2[d > 0].sum())
    low = min(pos, total - pos)
    return float(min(1.0, 2.0 * pmf[:low + 1].sum()))


def signed_rank_p(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank p-value for paired samples.

    Zero differences are dropped. The p-value is exact when the remaining
    absolute differences are free of ties; otherwise the normal
    approximation is used."""
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[d != 0]
    if d.size == 0:
        return 1.0
    if np.unique(np.abs(d)).size == d.size:
        return exact_signed_rank_p(x, y)
    for method in ("asymptotic", "approx"):      # name differs across SciPy
        try:
            return float(wilcoxon(d, method=method).pvalue)
        except ValueError:
            continue
    return float(wilcoxon(d).pvalue)


def holm_correct(pvals):
    """Holm step-down adjusted p-values (family-wise error control).
    Returns adjusted p-values in the original order (Holm, 1979)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, min(1.0, val))
        adj[idx] = running
    return adj


# ---------------------------------------------------------------------------
# Algorithm 1 — Cluster bootstrap by subject
# ---------------------------------------------------------------------------
def cluster_bootstrap(df: pd.DataFrame,
                      stat: Callable[[pd.DataFrame], float],
                      subject_col: str = "subject_id",
                      n_boot: int = 10_000,
                      seed: int = 42,
                      ci: float = 95.0) -> Dict[str, float]:
    """Resample SUBJECTS with replacement, keeping each subject's full
    response cluster intact, and return the bootstrap CI of `stat`.

    Resampling at the response level when responses share a subject
    typically narrows intervals and inflates false positives; keeping the
    cluster intact preserves the dependency structure."""
    rng = np.random.default_rng(seed)
    subjects = df[subject_col].unique()
    groups = {s: df[df[subject_col] == s] for s in subjects}
    draws = np.empty(n_boot)
    for b in range(n_boot):
        samp = rng.choice(subjects, size=len(subjects), replace=True)
        boot = pd.concat([groups[s] for s in samp], ignore_index=True)
        draws[b] = stat(boot)
    lo, hi = np.percentile(draws, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return {"mean": float(draws.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "significant": bool(lo > 0 or hi < 0)}


def cluster_bootstrap_delta_mae(df: pd.DataFrame,
                                subject_col: str = "subject_id",
                                n_boot: int = 10_000,
                                seed: int = 42,
                                ci: float = 95.0) -> Dict[str, float]:
    """Algorithm 1 for g = mean(err_B) - mean(err_A), without rebuilding the
    data frame in every draw. Same random stream as `cluster_bootstrap`, so
    both return the same interval for the same seed."""
    rng = np.random.default_rng(seed)
    subjects = df[subject_col].unique()
    d = (df["err_B"] - df["err_A"]).astype(float)
    grouped = d.groupby(df[subject_col])
    sums = grouped.sum().reindex(subjects).to_numpy()
    counts = grouped.size().reindex(subjects).to_numpy()
    pos = np.arange(len(subjects))
    draws = np.empty(n_boot)
    for b in range(n_boot):
        k = rng.choice(pos, size=len(pos), replace=True)
        draws[b] = sums[k].sum() / counts[k].sum()
    lo, hi = np.percentile(draws, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return {"observed": float(d.mean()), "mean": float(draws.mean()),
            "ci_lo": float(lo), "ci_hi": float(hi),
            "significant": bool(lo > 0 or hi < 0)}


# ---------------------------------------------------------------------------
# Algorithm 2 — Task-level decomposition with paired tests
# ---------------------------------------------------------------------------
@dataclass
class TaskResult:
    task: str
    n: int
    mae_A: float
    mae_B: float
    p: float                # p-value used for the call (Holm-adjusted by default)
    r_rb: float
    direction: str          # "A" | "B" | "ns"
    p_raw: float = float("nan")
    ci_lo: float = float("nan")   # bootstrap CI of the task-level MAE
    ci_hi: float = float("nan")   # difference (B - A)


def decompose(df: pd.DataFrame,
              task_col: str = "task_id",
              alpha: float = 0.05,
              multiplicity: Optional[str] = "holm",
              n_boot: int = 10_000,
              seed: int = 42) -> List[TaskResult]:
    """Per task: paired Wilcoxon test, rank-biserial effect size, and the
    bootstrap CI of the MAE difference (Algorithm 1 within the task).

    multiplicity: "holm" (default) applies Holm step-down family-wise
    correction across the task strata before the significance call;
    None uses raw per-task p-values. With few strata and extreme
    p-values the verdict rarely changes, but the corrected call is the
    defensible default when strata are many (paper, Sec. 7)."""
    rows = []
    for task, s in df.groupby(task_col):
        eA, eB = s["err_A"].values.astype(float), s["err_B"].values.astype(float)
        p = signed_rank_p(eA, eB)
        boot = cluster_bootstrap_delta_mae(s, n_boot=n_boot, seed=seed)
        rows.append([str(task), len(s), float(eA.mean()), float(eB.mean()),
                     p, rank_biserial(eA, eB), boot["ci_lo"], boot["ci_hi"]])
    pvals = [r[4] for r in rows]
    p_used = holm_correct(pvals) if multiplicity == "holm" else pvals
    out: List[TaskResult] = []
    for r, pu in zip(rows, p_used):
        direction = "ns"
        if pu < alpha:
            direction = "B" if r[5] > 0 else "A"  # positive r_rb: A's errors larger
        out.append(TaskResult(r[0], r[1], r[2], r[3], float(pu), r[5], direction,
                              p_raw=r[4], ci_lo=r[6], ci_hi=r[7]))
    return out


# ---------------------------------------------------------------------------
# Algorithm 3 — Aggregation-masking check
# ---------------------------------------------------------------------------
@dataclass
class ProtocolReport:
    pooled_p: float
    pooled_r_rb: float
    pooled_ci: Dict[str, float]
    tasks: List[TaskResult]
    alpha: float
    verdict: str = field(init=False)

    def __post_init__(self):
        sig_pos = [t for t in self.tasks if t.p < self.alpha and t.r_rb > 0]
        sig_neg = [t for t in self.tasks if t.p < self.alpha and t.r_rb < 0]
        pooled_ns = self.pooled_p >= self.alpha
        if sig_pos and sig_neg and pooled_ns:
            self.verdict = "FULL"        # Eq. (3): opposing established effects, null pool
        elif (sig_pos or sig_neg) and pooled_ns:
            self.verdict = "PARTIAL"
        else:
            self.verdict = "NONE"

    def to_markdown(self) -> str:
        L = [f"## Aggregation-Masking Protocol Report (alpha={self.alpha}; task-level p-values Holm-corrected by default)",
             f"**Pooled paired Wilcoxon:** p={self.pooled_p:.4g}, "
             f"r_rb={self.pooled_r_rb:+.3f}, "
             f"ΔMAE CI=[{self.pooled_ci['ci_lo']:+.3f}, {self.pooled_ci['ci_hi']:+.3f}]",
             "", "| task | n | MAE A | MAE B | ΔMAE 95% CI (B−A) | p | r_rb | winner |",
             "|---|---|---|---|---|---|---|---|"]
        for t in self.tasks:
            L.append(f"| {t.task} | {t.n} | {t.mae_A:.2f} | {t.mae_B:.2f} | "
                     f"[{t.ci_lo:+.2f}, {t.ci_hi:+.2f}] | "
                     f"{t.p:.3g} | {t.r_rb:+.3f} | {t.direction} |")
        L += ["", f"**Masking verdict: {self.verdict}**"]
        if self.verdict == "FULL":
            L.append("> Opposing task-level effects are individually established "
                     "while the pooled contrast is null. A pooled-only report "
                     "would certify equivalence contradicted by the evidence.")
        return "\n".join(L)


def run_protocol(df: pd.DataFrame,
                 alpha: float = 0.05,
                 n_boot: int = 10_000,
                 seed: int = 42,
                 multiplicity: Optional[str] = "holm") -> ProtocolReport:
    """Stages 1-4 in one call. `df` columns: subject_id, task_id, err_A, err_B.
    Task-level p-values are Holm-corrected by default (multiplicity=None
    disables)."""
    eA, eB = df["err_A"].values.astype(float), df["err_B"].values.astype(float)
    pooled_p = signed_rank_p(eA, eB)
    pooled_rrb = rank_biserial(eA, eB)
    pooled_ci = cluster_bootstrap_delta_mae(df, n_boot=n_boot, seed=seed)
    tasks = decompose(df, alpha=alpha, multiplicity=multiplicity,
                      n_boot=n_boot, seed=seed)
    return ProtocolReport(pooled_p, pooled_rrb, pooled_ci, tasks, alpha)
