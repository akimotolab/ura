"""Summarize AR-coating runs: success rate, evaluations to target, final quality.

    uv run python summarize.py ../../runs/ar_coating [--out summary.csv]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("root", type=Path)
ap.add_argument("--out", type=Path, default=None)
a = ap.parse_args()

rows = [pd.read_csv(f) for f in sorted(a.root.glob("*/seed_*_final.csv"))]
if not rows:
    raise SystemExit("no seed_*_final.csv found")
df = pd.concat(rows, ignore_index=True)
df["gap"] = df["best"] - df["target"]
g = df.groupby("method")
tab = pd.DataFrame({
    "runs": g.size(),
    "success": g["success"].sum().astype(int).astype(str) + "/" + g.size().astype(str),
    "fe_to_target_med": g["f_eval_to_target"].median(),
    "fe_to_target_iqr": g["f_eval_to_target"].agg(lambda s: np.nanpercentile(s, 75) - np.nanpercentile(s, 25)
                                                   if s.notna().any() else np.nan),
    "best_med_%": g["best"].median(),
    "gap_med_%": g["gap"].median(),
    "gap_max_%": g["gap"].max(),
    "grad_eval_med": g["grad_eval_total"].median(),
})
with pd.option_context("display.width", 200):
    print(tab.to_string(float_format=lambda v: f"{v:.4g}"))
if a.out:
    tab.to_csv(a.out)
