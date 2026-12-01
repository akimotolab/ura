"""Summarize ranking-fidelity logs (fid_* columns) into one table.

Usage
-----
    uv run python summarize.py PATH [PATH ...] [--out table.csv]

Each PATH is searched recursively for CSV files that contain fid_* columns:
  * experiments/continuous/out/<ts>/<config>/<fn>_<dx>_<dy>_<run>_log.csv
  * experiments/continuous/results_data/*_fidelity_trialNN.csv
  * experiments/mixed_categorical/out/.../cat_*_seed_<s>_log.csv

Runs are grouped by their path with the run/seed/trial index removed. For each
run we average the per-generation metrics; the table reports the median (and
IQR) of those run means across runs, plus the share of generations whose
tau_true is below 0.5 ("poor rankings").
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

RUN_ID = [
    (re.compile(r"_seed_\d+_log\.csv$"), ""),      # mixed-categorical
    (re.compile(r"_\d+_log\.csv$"), ""),           # continuous: ..._<run>_log.csv
    (re.compile(r"_trial\d+\.csv$"), ""),          # grey-box
]


def group_key(path: Path, root: Path) -> str:
    rel = str(path.relative_to(root))
    for pat, rep in RUN_ID:
        if pat.search(rel):
            return pat.sub(rep, rel)
    return rel


def per_run(df: pd.DataFrame) -> dict:
    out = {
        "tau_true": df["fid_tau_true"].mean(),
        "top_precision": df["fid_top_precision"].mean(),
        "best_correct": df["fid_best_correct"].mean(),
        "best_regret": df["fid_best_regret"].median(),
        "lower_gap": df["fid_lower_gap_med"].median(),
        "n_rounds": df["fid_n_rounds"].mean(),
        "poor_rank_share": (df["fid_tau_true"] < 0.5).mean(),
        "generations": len(df),
    }
    if df["fid_bot_precision"].notna().any():
        out["bot_precision"] = df["fid_bot_precision"].mean()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    rows = []
    for root in a.paths:
        for f in sorted(root.rglob("*.csv")):
            try:
                head = pd.read_csv(f, nrows=0)
            except Exception:
                continue
            if "fid_tau_true" not in head.columns:
                continue
            df = pd.read_csv(f)
            if df.empty:
                continue
            rows.append({"group": group_key(f, root), **per_run(df)})
    if not rows:
        raise SystemExit("no CSV files with fid_* columns found")

    runs = pd.DataFrame(rows)
    metrics = [c for c in runs.columns if c != "group"]

    def q(s, p):
        return np.nanpercentile(s, p) if s.notna().any() else np.nan

    table = runs.groupby("group").agg(
        n_runs=("tau_true", "size"),
        **{f"{m}_med": (m, "median") for m in metrics},
        **{f"{m}_iqr": (m, lambda s: q(s, 75) - q(s, 25)) for m in ("tau_true", "top_precision")},
    )
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(table.round(3).to_string())
    if a.out:
        table.to_csv(a.out)
        print(f"saved {a.out}")


if __name__ == "__main__":
    main()
