#!/usr/bin/env bash
# Run experiments and regenerate their tables and figures.
#
#   scripts/reproduce.sh [EXPERIMENT ...]      (default: all)
#
# Environment:
#   JOBS   parallel processes (default: number of CPUs)
#   SEEDS  runs per setting (default 20, as in the paper; use e.g. 2 for a quick test)
#
# Experiments (see README.md for what each reproduces and its cost):
#   smd_wra smd_dims smd_sens greybox greybox_alt greybox_tau
#   mixed_vary_k mixed_vary_alpha mixed_ablation mixed_fidelity mixed_diagnostic
#   safeguard ar_coating ar_coating_n10
# Runs go to runs/, outputs to results/. Interrupted campaigns resume where they
# stopped; delete runs/<experiment> and runs/.state/<experiment> to start over.
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS=${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || nproc)}
SEEDS=${SEEDS:-20}
ALL="smd_wra smd_dims smd_sens greybox greybox_alt greybox_tau mixed_vary_k mixed_vary_alpha
mixed_ablation mixed_fidelity mixed_diagnostic safeguard ar_coating ar_coating_n10"

uv sync --frozen --group dev
mkdir -p results
status=0
for e in ${@:-$ALL}; do
  echo "######## $e"
  case $e in
  greybox_tau)
    (cd experiments/continuous && uv run --frozen python plot_ranking_tau_vary_dy.py \
       --jobs "$JOBS" --trials "$SEEDS" --data-dir ../../runs/greybox_tau \
       --out ../../results/plot_ranking_tau_vary_dy.pdf) || status=1 ;;
  mixed_diagnostic)
    scripts/analyze.sh mixed_diagnostic || status=1 ;;
  *)
    uv run --frozen python scripts/make_jobs.py --seeds "$SEEDS" --out runs/.jobs "$e"
    scripts/run_jobs.sh "runs/.jobs/$e.tsv" "$JOBS" "runs/.state/$e" || status=1
    case $e in
      mixed_fidelity) scripts/analyze.sh fidelity ;;
      *) scripts/analyze.sh "$e" ;;
    esac || status=1 ;;
  esac
done
scripts/analyze.sh fidelity || status=1
exit $status
