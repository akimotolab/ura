"""Early-stopping safeguard table (paper: Table "safeguard").

    uv run python summarize_safeguard.py SAFEGUARD_DIR [--csv runs.csv]

SAFEGUARD_DIR is runs/safeguard from scripts/make_jobs.py, with smd/, greybox/
and mixed/ sub-directories. Variants: plain early stopping ("ES"), selection
refinement ("ES+top", safeguard preset "top"), and no early stopping.

Success means reaching the target 1e-6. Reported FEs are medians over the
successful runs of the FEs at the first generation reaching the target
(grey-box; gradient calls not counted) or at termination (SMD/WRA and
mixed-categorical, which stop at the target).
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

ORDER = {"ES": 0, "ES+top": 1, "no early stopping": 2}


def read_final(f):
    with open(f) as fh:
        return {k: float(v) for k, v in (line.strip().split(",") for line in fh if line.strip())}


def smd_rows(root):
    rows = []
    variants = {"standard": "ES", "standard+sg-top": "ES+top", "ablate_es": "no early stopping"}
    for f in glob.glob(f"{root}/smd/*/*_final.csv"):
        var = variants.get(os.path.basename(os.path.dirname(f)))
        if var is None:
            continue
        m = re.search(r"/(SMD\d+|WRA\d+)_\d+_\d+_(\d+)_final\.csv$", f)
        d = read_final(f)
        ok = d["f_upper_acc"] <= 1e-6
        rows.append(dict(setting="SMD/WRA", instance=m[1], variant=var, seed=int(m[2]), success=ok,
                         fe=d["f_upper_calls"] + d["f_lower_calls"], tau=np.nan))
    return rows


def greybox_rows(root):
    rows = []
    for f in glob.glob(f"{root}/greybox/*_trial*.csv"):
        if "_fidelity_" in f:
            continue
        m = re.match(r"x10_y(\d+)_qcoupling_(cond\w+?)_(URA-L-BFGS.*)_trial(\d+)\.csv",
                     os.path.basename(f))
        dy, cond, meth, t = m.groups()
        if cond != "cond1e4":
            continue
        sg = re.search(r"sg-(\w+)", meth)
        base = re.sub(r"_sg-.*", "", meth)
        var = "ES+top" if sg and sg[1] == "top" else ("no early stopping" if "no-es" in base else "ES")
        tr = pd.read_csv(f)
        fid = f.replace(f"_trial{t}", f"_fidelity_trial{t}")
        tau = pd.read_csv(fid).fid_tau_true.mean() if os.path.exists(fid) else np.nan
        hit = tr.index[tr.f_upper_min < 1e-6]
        rows.append(dict(setting="grey-box, " + ("no WS" if "no-ws" in base else "WS"),
                         instance=f"d_y={dy}", variant=var, seed=int(t), success=len(hit) > 0,
                         fe=tr.total_calls[hit[0]] if len(hit) else np.nan, tau=tau))
    return rows


def mixed_rows(root):
    rows = []
    variants = {"warm_noearlystop": "no early stopping", "warm_earlystop_sg-none": "ES",
                "warm_earlystop_sg-top": "ES+top"}
    for f in glob.glob(f"{root}/mixed/*/*/*/*_final.csv"):
        var_dir, problem = f.split("/mixed/")[1].split("/")[:2]
        if var_dir not in variants:
            continue
        inst = "RE-illcond" if problem.endswith("RE-illcond") else problem.split("-")[-1]
        fin = pd.read_csv(f).iloc[0]
        log = pd.read_csv(f.replace("_final.csv", "_log.csv"))
        rows.append(dict(setting="mixed-categorical", instance=inst, variant=variants[var_dir],
                         seed=int(re.search(r"seed_(\d+)_final", f)[1]), success=fin.f_acc < 1e-6,
                         fe=fin.f_eval, tau=log.fid_tau_true.mean()))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    d = pd.DataFrame(smd_rows(a.root) + greybox_rows(a.root) + mixed_rows(a.root))
    if a.csv:
        d.to_csv(a.csv, index=False)

    def agg(g):
        s = g[g.success]
        fe = f"{np.median(s.fe):.1E}" if len(s) else "-"
        return pd.Series({"successes": f"{int(g.success.sum())}/{len(g)}", "FEs (median)": fe,
                          "tau (median)": round(float(g.tau.median()), 3)})

    t = (d.groupby(["setting", "instance", "variant"]).apply(agg, include_groups=False)
         .reset_index())
    t["o"] = t.variant.map(ORDER)
    t = t.sort_values(["setting", "instance", "o"]).drop(columns="o")
    pd.set_option("display.width", 200)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
