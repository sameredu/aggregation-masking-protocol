"""
synthetic/make_frozen_schema_corpus.py

Writes a SYNTHETIC evaluation file with exactly the columns that
reproduce_all.py reads from the private frozen file, so the complete
analysis path can be executed without any real student data:

    python synthetic/make_frozen_schema_corpus.py
    python reproduce_all.py --data synthetic/synthetic_corpus.xlsx --out results/synthetic_run

The file plants opposing task-conditional effects (system A better on Q5,
system B better on Q7). Every value is random; the numbers produced from
it are illustrative and are NOT the results reported in the paper.
"""
import argparse
import numpy as np
import pandas as pd

ITEMS = [  # question_id, language, routed deterministically?
    ("CS5_Q1", "ar", True), ("CS5_Q2", "ar", True), ("CS5_Q3", "ar", True),
    ("CS5_Q4", "ar", True), ("CS5_Q5", "mixed", False), ("CS5_Q6", "ar", False),
    ("CS5_Q7", "ar", False),
]
NOISE = {  # (sd of system A, sd of system B, bias of B) on open items
    "CS5_Q5": (9, 26, -6), "CS5_Q6": (18, 15, -4), "CS5_Q7": (30, 11, -3),
}


def snap(x, step=10):
    return float(np.clip(np.round(x / step) * step, 0, 100))


def generate(n_students=82, seed=42):
    rng = np.random.default_rng(seed)
    rows, rid = [], 0
    for s in range(n_students):
        sid = f"syn{seed:02d}{s:04d}"
        ability = rng.normal(68, 16)
        for qid, lang, routed in ITEMS:
            human = snap(ability + rng.normal(0, 14))
            if routed:
                tech1 = snap(human + rng.normal(0, 3))
                a = b = tech1
            else:
                tech1 = snap(human + rng.normal(0, 20))
                sa, sb, bias_b = NOISE[qid]
                a = snap(human + rng.normal(0, sa))
                b = snap(human + bias_b + rng.normal(0, sb))
            rows.append({"record_id": rid, "question_id": qid, "student_hash": sid,
                         "language": lang, "tech1_score": tech1,
                         "score_0_100.1": a, "qwen25_score": b,
                         "Mark_Human_Tech": human})
            rid += 1
    df = pd.DataFrame(rows)
    # like the real file: 3 missing System A scores in Q5 and 1 in Q6
    for qid, k in (("CS5_Q5", 3), ("CS5_Q6", 1)):
        gone = rng.choice(df.index[df.question_id == qid], size=k, replace=False)
        df.loc[gone, "score_0_100.1"] = np.nan
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--students", type=int, default=82)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="synthetic/synthetic_corpus.xlsx")
    args = ap.parse_args()
    df = generate(args.students, args.seed)
    df.to_excel(args.out, index=False)
    print(f"wrote {args.out}  rows={len(df)}  students={df.student_hash.nunique()}")
