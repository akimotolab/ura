# Upper-Level Ranking Approximation (URA)

Code for the paper *Accelerating Black-Box Bilevel Optimization with Rank-Based
Upper-Level Value Function Approximation*: the URA framework (URA-CMA-ES,
URA-L-BFGS and URA-ASNG), the benchmark problems, and scripts that reproduce
every table and figure of the paper and its supplementary material.

The baselines BL-CMA-ES and BOC are not included, since we do not have the
rights to redistribute them. Everything else, including the URA columns of the
tables that compare against them, is reproduced by the scripts below.

## Installation

We use [uv](https://docs.astral.sh/uv/). Python 3.14 is required.

```bash
uv sync --group dev
```

## Using URA

```python
import numpy as np
from ura.bilevel_cma import BilevelCMA
from ura.benchmarks.smd import SMD1

p = SMD1(20, 20)
opt = BilevelCMA(p.f_upper, p.f_lower, 20, 20, p.xu_bound, p.xl_bound,
                 is_x_bounded=True, is_y_bounded=True, true_upper_min=0.0, random_seed=0)
opt.optimize()
```

See `experiments/continuous/run_experiment.py` (`URA_PARAMS`) for the settings
used in the paper, and `experiments/mixed_categorical/config/` for URA-ASNG.

## Reproducing the paper

```bash
scripts/reproduce.sh                      # everything
scripts/reproduce.sh smd_wra greybox      # selected experiments
SEEDS=2 JOBS=8 scripts/reproduce.sh smd_dims   # quick test: 2 runs per setting, 8 processes
```

Each experiment writes a job list (`scripts/make_jobs.py`), runs it with one
single-threaded process per job (`scripts/run_jobs.sh`, `JOBS` processes in
parallel, default: all CPUs), and then calls `scripts/analyze.sh`, which writes
the tables and figures to `results/`. Raw runs go to `runs/<experiment>/`.
Campaigns can be interrupted and resumed: finished jobs are recorded in
`runs/.state/` and skipped. `scripts/analyze.sh [EXPERIMENT ...]` regenerates
the outputs from existing runs. The job lists are plain text, so they can also
be split across machines.

Runs are seeded, so results are reproducible up to floating-point differences
across platforms and library versions.

| Paper item | Content | Experiment | Output in `results/` |
|---|---|---|---|
| Fig. 1 | ECDF of runs reaching the target, SMD/WRA | `smd_wra` | `plot_ecdf_smd_wra.pdf` (URA only, see below) |
| Tables 2, 3 | SMD and WRA results (URA-CMA-ES columns) | `smd_wra` | `table_smd_wra.txt` |
| Table 4 | Scaling in $d_x$ and $d_y$ | `smd_dims` (needs `smd_wra`) | `table_dims.txt` |
| Fig. 2, Table S6 | Mixed-categorical, varying $K$ | `mixed_vary_k` | `plot_vary_k.pdf`, `table_mixed_stats.tex` |
| Fig. 3, Table S5 | Mixed-categorical, varying $a$ | `mixed_vary_alpha` | `plot_alpha_compare.pdf`, `table_alpha_stats.tex` |
| Figs. 4, 10, Table S7 | Grey-box, varying $d_y$, and its ablation | `greybox` | `plot_vary_dy.pdf`, `plot_vary_dy_ablation.pdf`, `table_greybox_stats.tex` |
| Fig. 5 | Grey-box vs. alternating CMA-ES/L-BFGS | `greybox_alt` | `plot_vary_dy_alt.pdf` |
| Tables 5, 6, Fig. 6 | Anti-reflective coating, $N=5$ and $N=10$ | `ar_coating`, `ar_coating_n10` | `table_ar_coating*.txt`, `plot_ar_coating.pdf` |
| Fig. 7 | URA-CMA-ES ablations on SMD/WRA | `smd_wra` | `ablation_smd_wra.pdf` |
| Fig. 8 | URA-ASNG ablations, varying $K$ | `mixed_ablation` | `plot_vary_k_bilevel_ablation.pdf` |
| Fig. 9 | Lower-level trajectories within one generation | `mixed_diagnostic` | `plot_ura_diagnostic.pdf` |
| Table 7, Tables S3, S4 | Ranking fidelity at the early-stopping point | `smd_wra`, `greybox`, `mixed_fidelity` | `table_fidelity.txt`, `fidelity_summary.csv` |
| Table 8 | Early-stopping safeguard | `safeguard` | `table_safeguard.txt` |
| Tables S1, S2 | Sensitivity to $\tau_\mathrm{threshold}$, $N_\omega$, $c_{\max}$, lower-level cap | `smd_sens` (needs `smd_wra`) | `table_tau.txt`, `table_sens.txt` |
| Fig. S1 | Grey-box ranking correlation over iterations | `greybox_tau` | `plot_ranking_tau_vary_dy.pdf` |

Notes:

- **Baselines.** Fig. 1 and Tables 2 and 3 also show BL-CMA-ES and BOC. To add
  them, run the baselines from their authors' code and pass per-run summaries
  in the format of `runs/smd_wra/summary.json` to
  `experiments/continuous/plot_ecdf_smd_wra.py --baseline NAME=PATH`. The
  Wilcoxon tests in the supplementary tables use a Bonferroni correction over
  all 117 comparisons of the paper, including those against the baselines
  (`--total-hypotheses 117`).
- **Tables.** Scripts that produce `.txt` tables print the numbers reported in
  the paper; the LaTeX layout of those tables was written by hand.
- **Budgets.** The $K$ and $a$ sweeps and the URA-ASNG ablation use $5\times10^6$
  evaluations; the figures count failed runs at $10^6$ and the statistics tables
  at $5\times10^6$. The other mixed-categorical runs use $10^6$.

### Compute cost

Single-core time measured on our machines for 20 seeds, where recorded:

| Part | Core-hours |
|---|---|
| `smd_wra`, configuration `standard` / `ablate_es` | 12 / 21 |
| `greybox`, URA-L-BFGS full / no-es / no-ws / no-es-no-ws | 4 / 16 / 28 / 24 |
| `mixed_fidelity` | 8 |
| AR reference table (`sweep_reference.py`; included, need not be rerun) | about 40 |

Single SMD/WRA runs take a few minutes; single grey-box runs without warm
starting take up to an hour. The other campaigns were not timed.

## Layout

```
src/ura/                    the package
  bilevel_cma.py            URA-CMA-ES and the grey-box variants (URA-L-BFGS, ...)
  bilevel_asng.py           URA-ASNG (mixed-categorical); bilevel_asng_lbfgs.py with an L-BFGS lower level
  asng.py, catcma.py, ddcma.py, common.py
  ranking_fidelity.py, fidelity_oracles.py   ranking-fidelity measurement (never counted as FEs)
  benchmarks/               SMD, WRA, mixed-categorical and anti-reflective coating problems
experiments/
  continuous/               SMD/WRA (run_single.py, run_experiment.py) and grey-box
                            (run_linear_coupling.py) runs, plots and tables
  mixed_categorical/        URA-ASNG, CatCMA and ICatCMA runs (run_experiment_multi.py,
                            config/), plots and tables
  ar_coating/               anti-reflective coating benchmark (see its README)
  fidelity/                 ranking-fidelity and safeguard summaries, oracle check
scripts/                    make_jobs.py, run_jobs.sh, reproduce.sh, analyze.sh
```

## Acknowledgements 
The SMD problem suite `src/ura/benchmarks/smd.py` is a Python reimplementation of the functions described in
[<a href="#ref1">1</a>]
.
The code for the dd-CMA-ES algorithm used within URA-CMA-ES is adapted 
from [<a href="#ref2">2</a>, <a href="#ref3">3</a> (paper)], and the
code for the WRA problem suite `src/ura/benchmarks/minmax.py` is adapted from [<a
href="#ref4">4</a>, <a href="#ref5">5</a> (paper)].

## References
<a id="ref1">[1]</a> Sinha, A., Malo, P., & Deb, K. (2014). Test problem construction for single-objective bilevel optimization. *Evolutionary Computation, 22*(3), 439-477.

<a id="ref2">[2]</a> `https://gist.github.com/youheiakimoto/1180b67b5a0b1265c204cba991fa8518`

<a id="ref3">[3]</a> Akimoto, Y., & Hansen, N. (2020). Diagonal acceleration for covariance matrix adaptation evolution strategies. *Evolutionary Computation, 28*(3), 405-435.

<a id="ref2">[4]</a> `https://github.com/akimotolab/worstcase-ranking-approximation`

<a id="ref3">[5]</a> Miyagi, A., Miyauchi, Y., Maki, A., Fukuchi, K., Sakuma, J., & Akimoto, Y. (2023). Covariance matrix adaptation evolutionary strategy with worst-case ranking approximation for min–max optimization and its application to berthing control tasks. *ACM Transactions on Evolutionary Learning, 3*(2), 1-32.

## License

MIT; see `LICENSE`.
