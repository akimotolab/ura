# Broadband anti-reflective coating benchmark

A mixed-categorical problem based on a real design task. Each of the N layers in a
thin-film stack on BK7 glass has a material (categorical, K = 5:
MgF2, SiO2, Al2O3, Si3N4, TiO2) and a thickness (continuous, 0–300 nm). The
objective is the mean reflectance in percent over 400–1100 nm at normal
incidence. Box constraints only. See `ura.benchmarks.ar_coating`.

| script | purpose |
|---|---|
| `validate_tmm.py` | optics vs. PyMoosh (`uv run --with pymoosh python validate_tmm.py`) |
| `reference_accuracy.py` | multi-start L-BFGS-B vs. differential evolution as the per-stack reference |
| `sweep_reference.py` | exhaustive Φ(c) for all K^N stacks → `reference_5x5.csv` (≈1 h on 40 cores) |
| `run_ar_coating.py` | one method × one seed; writes `<out>/<method>/seed_<s>_{trace,final}.csv` |
| `summarize.py` | success counts, evaluations to target, final gap |

## Methods

`asng-lbfgs[-noes]` (URA with ASNG upper level and L-BFGS lower level, using the
analytic gradient), `asng-cma[-noes]` (URA with ASNG upper level and CMA-ES lower
level), `catcma`, `icatcma`. The last four reuse the paper's YAML settings in
`../mixed_categorical/config`. Success means the best value is ≤ Φ* + tol, where
Φ* is the best entry of the reference table. Evaluations exclude gradient calls,
which are reported separately.

## Reproduce

From the repository root, `scripts/reproduce.sh ar_coating ar_coating_n10`
(see the top-level README). `reference_5x5.csv` is included; to recompute it:

```bash
cd experiments/ar_coating
uv run python sweep_reference.py --out reference_5x5.csv --workers 8
```
