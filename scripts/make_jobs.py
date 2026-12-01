"""Write the job lists for every experiment in the paper.

    python scripts/make_jobs.py [--seeds 20] [--out jobs] [EXPERIMENT ...]

Writes <out>/<experiment>.tsv, one "<job_id>\\t<command>" per line, to be run
from the repository root with scripts/run_jobs.sh. Results go under runs/.
With no EXPERIMENT, all lists are written. --seeds N (N < 20) gives a smaller
campaign for testing; the paper uses 20.
"""

import argparse
import csv
import os

PY = "uv run --frozen python"
SMD = [f"SMD{i}" for i in range(1, 9)]
WRA = [f"WRA{i}" for i in range(1, 12)]
SMD_SUBSET = ["SMD1", "SMD2", "SMD5", "SMD7"]
GB_DY = [10, 30, 100, 300, 1000]
GB_ABLATIONS = {"no-es": "URA-L-BFGS (no-es)", "no-ws": "URA-L-BFGS (no-ws)",
                "no-es-no-ws": "URA-L-BFGS (no-es-no-ws)"}
GB_FIG_METHODS = "URA-L-BFGS,URA-CMA-ES,CMA-ES (black-box),L-BFGS (white-box)"
MC_ABLATIONS = ["warm_earlystop", "warm_noearlystop", "nowarm_earlystop", "nowarm_noearlystop"]
MC_BUDGET = 5_000_000  # budget of the K / a sweeps and their ablation


def single(problem, config, seed, out, extra=""):
    return f"cd experiments/continuous && {PY} run_single.py {problem} {config} {seed} --out ../../{out}{extra}"


def greybox(dy, trial, methods, out, extra=""):
    return (f"cd experiments/continuous && URA_DATA_DIR=../../{out} {PY} run_linear_coupling.py "
            f"--dim-y {dy} --trial {trial} --methods '{methods}'{extra}")


def mixed(config, seed, out, extra=""):
    return (f"cd experiments/mixed_categorical && {PY} run_experiment_multi.py "
            f"--config config/{config}.yaml --seed {seed} --output-dir ../../{out}{extra}")


def ar(method, seed, out, extra=""):
    cap = " --max-iter-lower 500" if method.startswith("asng") else ""
    return (f"cd experiments/ar_coating && {PY} run_ar_coating.py --method {method} "
            f"--seed {seed} --out ../../{out}{cap}{extra}")


def experiments(S):
    E = {}
    # SMD/WRA, d=20: Fig. ecdf, Fig. ablation_smd_wra, Tables smd/wra, Table fidelity_smd
    E["smd_wra"] = [(f"{c}_{p}_{s}", single(p, c, s, "runs/smd_wra"))
                    for c in ("standard", "ablate_es", "ablate_ws_a", "ablate_ws_b")
                    for p in SMD + WRA for s in S]
    # Scaling in d_x, d_y: Table dims ((20, 20) comes from smd_wra)
    E["smd_dims"] = [(f"{p}_{dx}_{dy}_{s}",
                      single(p, "standard", s, "runs/smd_dims", f" --dx {dx} --dy {dy}"))
                     for dx, dy in ((5, 20), (10, 20), (10, 10), (10, 40), (20, 10), (40, 10))
                     for p in SMD_SUBSET for s in S]
    # Hyperparameter sensitivity: supplement Tables tau and sens
    sweeps = ([f"--tau-thr {t}" for t in (0.3, 0.5, 0.8, 0.9, 1.1)]
              + [f"--n-omega-mult {m}" for m in (1, 2, 6)]
              + [f"--cmax {c}" for c in (2, 5, 10)]
              + [f"--max-iter-lower {c}" for c in (20, 100, 200)])
    E["smd_sens"] = [(f"{f.split()[0][2:]}{f.split()[1]}_{p}_{s}",
                      single(p, "standard", s, "runs/smd_sens", " " + f))
                     for f in sweeps for p in SMD_SUBSET for s in S]
    # Grey-box: Fig. vary_dy, Fig. vary_dy_ablation, supplement Tables fidelity_gb, greybox_stats
    E["greybox"] = [(f"gb_full_y{dy}_{t}", greybox(dy, t, GB_FIG_METHODS, "runs/greybox", " --fidelity"))
                    for dy in GB_DY for t in S]
    E["greybox"] += [(f"gb_{ab}_y{dy}_{t}",
                      greybox(dy, t, label, "runs/greybox", f" --ablation {ab} --fidelity"))
                     for ab, label in GB_ABLATIONS.items() for dy in GB_DY for t in S]
    # Grey-box vs. the alternating baseline over kappa(A): Fig. vary_dy_alt
    alt = "URA-L-BFGS,Alt-CMA-LBFGS (N=1),Alt-CMA-LBFGS (N=10),Alt-CMA-LBFGS (N=100)"
    E["greybox_alt"] = [(f"alt_y{dy}_{t}",
                         greybox(dy, t, alt, "runs/greybox_alt", " --cond-exps 0,1,2,3,4"))
                        for dy in (10, 100, 1000) for t in S]
    # Mixed-categorical: Figs. vary_k, alpha_compare, vary_k_bilevel_ablation; supplement stats tables
    b = f" --max-f-eval {MC_BUDGET}"
    E["mixed_vary_k"] = [(f"{o}_K{k}_{s}", mixed(f"{o}_5_5_k5", s, f"runs/mixed_vary_k/{o}/K{k}",
                                                  f" --cat-k {k}{b}"))
                         for o in ("catcma", "icatcma", "asng") for k in (2, 3, 4, 5) for s in S]
    E["mixed_vary_alpha"] = [(f"{o}_a{a}_{s}",
                              mixed(f"{o}_5_5_k5_alpha0_identity", s, f"runs/mixed_vary_alpha/{o}/K5",
                                    f" --cat-k 5 --alpha {a}{b}"))
                             for o in ("catcma", "asng") for a in (0, 1, 2, 4, 8, 16, 32, 64, 128)
                             for s in S]
    E["mixed_ablation"] = [(f"{c}_K{k}_{s}", mixed(f"asng_5_5_k5_{c}", s,
                                                    f"runs/mixed_ablation/{c}/K{k}", f" --cat-k {k}{b}"))
                           for c in MC_ABLATIONS for k in (2, 3, 4, 5) for s in S]
    # Mixed-categorical ranking fidelity: supplement Table fidelity_mc (budget 1e6)
    E["mixed_fidelity"] = [(f"{c}_{s}", mixed(f"asng_5_5_k5_{c}", s, f"runs/mixed_fidelity/{c}",
                                              " --fidelity"))
                           for c in MC_ABLATIONS for s in S]
    # Early-stopping safeguard: Table safeguard
    sg = []
    for p in ("SMD1", "SMD5", "SMD6", "SMD8", "WRA2", "WRA5"):
        for s in S:
            sg.append((f"smd_plain_{p}_{s}", single(p, "standard", s, "runs/safeguard/smd")))
            sg.append((f"smd_top_{p}_{s}", single(p, "standard", s, "runs/safeguard/smd",
                                                   " --safeguard top")))
            sg.append((f"smd_noes_{p}_{s}", single(p, "ablate_es", s, "runs/safeguard/smd")))
    for dy in (30, 100):
        for ab, label, nes, nes_label in (
                ("no-ws", "URA-L-BFGS (no-ws)", "no-es-no-ws", "URA-L-BFGS (no-es-no-ws)"),
                ("full", "URA-L-BFGS", "no-es", "URA-L-BFGS (no-es)")):
            for t in S:
                for g in ("none", "top"):
                    sg.append((f"gb_{ab}_sg-{g}_y{dy}_{t}",
                               greybox(dy, t, label, "runs/safeguard/greybox",
                                       f" --ablation {ab} --fidelity --safeguard {g} --cond-exps 4")))
                sg.append((f"gb_{nes}_y{dy}_{t}", greybox(dy, t, nes_label, "runs/safeguard/greybox",
                                                          f" --ablation {nes} --fidelity --cond-exps 4")))
    for s in S:
        sg.append((f"mc_noes_{s}", mixed("asng_5_5_k5_warm_noearlystop", s,
                                         "runs/safeguard/mixed/warm_noearlystop", " --fidelity")))
        for g in ("none", "top"):
            sg.append((f"mc_sg-{g}_{s}", mixed("asng_5_5_k5_warm_earlystop", s,
                                               f"runs/safeguard/mixed/warm_earlystop_sg-{g}",
                                               f" --fidelity --safeguard {g}")))
    E["safeguard"] = sg
    # Anti-reflective coating: Tables ar_coating, ar_coating_n10 and Fig. ar_coating
    with open("experiments/ar_coating/reference_5x5.csv") as fh:
        phi5 = min(float(r["phi"]) for r in csv.DictReader(fh))
    methods = ["asng-lbfgs", "asng-lbfgs-noes", "asng-cma", "asng-cma-noes", "catcma", "icatcma"]
    E["ar_coating"] = [(f"ar5_{m}_{s}", ar(m, s, "runs/ar_coating", " --table reference_5x5.csv"
                                           + (" --fidelity" if m.startswith("asng") else "")))
                       for m in methods for s in S]
    E["ar_coating_n10"] = [(f"ar10_{m}_{s}",
                            ar(m, s, "runs/ar_coating_n10",
                               f" --n-layers 10 --target-value {phi5:.12g} --no-stop-at-target"
                               " --max-f-eval 10000000"))
                           for m in methods for s in S]
    return E


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("experiments", nargs="*")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out", default="jobs")
    a = ap.parse_args()
    E = experiments(range(a.seeds))
    names = a.experiments or list(E)
    os.makedirs(a.out, exist_ok=True)
    for n in names:
        with open(os.path.join(a.out, f"{n}.tsv"), "w") as f:
            f.writelines(f"{i}\t{c}\n" for i, c in E[n])
        print(f"{a.out}/{n}.tsv: {len(E[n])} jobs")


if __name__ == "__main__":
    main()
