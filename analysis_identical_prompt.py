#!/usr/bin/env python3
"""
analysis_identical_prompt.py — Section 6.6: agreement per language and per
task when both models grade with the same prompt. Version 1.2.0.

    python analysis_identical_prompt.py --data private/identical_prompt.csv --out results/paper

Input (not distributed), one row per response, model and condition:

    student_hash, question_id, language, condition, model, human, score

`language` is ar, en or mixed (responses without letters: unknown). `condition` names the grounding of the run
(for example ungrounded, rubric, encyclopedic). `model` is llama3.2 or
qwen2.5. Scores are on 0-100. The paper reports the rubric condition. The output holds aggregate numbers only.
"""
import argparse
from pathlib import Path

import pandas as pd

from reproduce_all import qwk_int

COLUMNS = ["student_hash", "question_id", "language", "condition", "model",
           "human", "score"]


def summarise(df):
    rows = []
    for (cond, model), s in df.groupby(["condition", "model"]):
        groups = [("all", "all", s)]
        groups += [("language", k, v) for k, v in s.groupby("language")]
        groups += [("task", k, v) for k, v in s.groupby("question_id")]
        for kind, key, v in groups:
            if len(v) < 10:          # too few responses for a kappa
                continue
            rows.append({"condition": cond, "model": model, "group": kind,
                         "value": key, "n": len(v),
                         "qwk": round(float(qwk_int(v.human, v.score)), 4),
                         "mae": round(float((v.score - v.human).abs().mean()), 4)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="private/identical_prompt.csv")
    ap.add_argument("--out", default="results/paper")
    args = ap.parse_args()
    df = pd.read_csv(args.data)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"[ERROR] missing columns: {missing}")
    df = df.dropna(subset=["human", "score"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t = summarise(df)
    t.to_csv(out / "S66_identical_prompt.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
