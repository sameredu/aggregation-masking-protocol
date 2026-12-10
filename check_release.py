#!/usr/bin/env python3
"""Run before publishing: refuses a release that is incomplete or that
contains student-level data.    python check_release.py"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NEED = ["prompts/system_A_prompt.txt", "prompts/system_B_prompt.txt",
        "prompts/system_A_answer_key.txt", "prompts/system_B_answer_key.txt",
        "prompts/identical_prompt.txt", "prompts/generation_settings.json",
        "results/paper/T2_overall_metrics.csv",
        "results/paper/T3_cluster_bootstrap.csv",
        "results/paper/T4_per_question.csv",
        "results/paper/S66_identical_prompt.csv",
        "results/paper/Fig2.png", "results/paper/Fig3.png"]
VERSION = "1.2.0"

problems = [f"missing: {f}" for f in NEED if not (ROOT / f).exists()]
for f in ("amprotocol/__init__.py", "CITATION.cff", ".zenodo.json", "CHANGELOG.md"):
    if VERSION not in (ROOT / f).read_text(encoding="utf-8"):
        problems.append(f"version {VERSION} not found in {f}")
for f in ROOT.rglob("*"):
    rel = f.relative_to(ROOT).as_posix()
    if rel.startswith((".git/", "private/")) or not f.is_file():
        continue
    if f.suffix in (".xlsx", ".xls") and rel != "synthetic/synthetic_corpus.xlsx":
        problems.append(f"spreadsheet in the release: {rel}")
    if f.suffix == ".csv" and "student_hash" in f.read_text(encoding="utf-8")[:500]:
        problems.append(f"student-level table in the release: {rel}")
    if rel.startswith("prompts/") and re.search(r"[\w.]+@[\w.]+", f.read_text(encoding="utf-8")):
        problems.append(f"e-mail address in {rel}")
print("\n".join(problems) if problems else "Ready to publish.")
sys.exit(bool(problems))
