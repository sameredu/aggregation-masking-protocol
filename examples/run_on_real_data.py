"""
examples/run_on_real_data.py — adapter: run the protocol on the private
paired-scores file written by reproduce_all.py --save-paired.
Only the open-ended (LLM-graded) subset enters the paired comparison.

Usage: python examples/run_on_real_data.py path/to/paired_scores_N570.csv
"""
import sys, pathlib
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from amprotocol import run_protocol

OPEN = {"CS5_Q5", "CS5_Q6", "CS5_Q7"}

def adapt(path: str) -> pd.DataFrame:
    p = pd.read_csv(path)
    p = p[p.question_id.isin(OPEN)]
    return pd.DataFrame({
        "subject_id": p.student_hash,
        "task_id": p.question_id,
        "err_A": (p.sysA - p.human).abs(),
        "err_B": (p.sysB - p.human).abs(),
    })

if __name__ == "__main__":
    df = adapt(sys.argv[1])
    print(run_protocol(df, alpha=0.05, n_boot=10_000, seed=42).to_markdown())
