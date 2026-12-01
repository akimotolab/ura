#!/usr/bin/env bash
# Regenerate the paper's tables and figures from the runs under runs/.
#
#   scripts/analyze.sh [EXPERIMENT ...]      (default: every experiment with runs)
#
# Outputs go to results/: figures as PDF, tables as printed text (.txt) or LaTeX
# (.tex). Experiments are those of scripts/make_jobs.py, plus greybox_tau and
# mixed_diagnostic (see scripts/reproduce.sh) and fidelity (the ranking-fidelity
# tables, from smd_wra, greybox and mixed_fidelity).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
OUT=$ROOT/results
RUNS=$ROOT/runs
mkdir -p "$OUT"
PY="uv run --frozen python"
ALL="smd_wra smd_dims smd_sens greybox greybox_alt greybox_tau mixed_vary_k mixed_vary_alpha
mixed_ablation mixed_diagnostic fidelity safeguard ar_coating ar_coating_n10"
# Bonferroni correction over all 117 comparisons of the paper (incl. the baselines)
NTESTS=117

have() { [ -d "$RUNS/$1" ] || { echo "skip $2: no $RUNS/$1"; return 1; }; }
say() { echo "== $1"; }

analyze() {
  case $1 in
  smd_wra) have smd_wra "$1" || return 0
    say "SMD/WRA (Fig. ecdf, Fig. ablation_smd_wra, Tables smd and wra)"
    cd "$ROOT/experiments/continuous"
    $PY collect_summary.py "$RUNS/smd_wra"
    $PY plot_ecdf_smd_wra.py "$RUNS/smd_wra/summary.json" --out "$OUT/plot_ecdf_smd_wra.pdf"
    $PY plot_ablation_smd_wra.py "$RUNS/smd_wra/summary.json" --out "$OUT/ablation_smd_wra.pdf"
    $PY table_smd_wra.py "$RUNS/smd_wra" --csv "$OUT/smd_wra_gap_runs.csv" | tee "$OUT/table_smd_wra.txt" ;;
  smd_dims) have smd_dims "$1" || return 0; have smd_wra "$1" || return 0
    say "Scaling in d_x, d_y (Table dims)"
    cd "$ROOT/experiments/continuous"
    $PY summarize_sweeps.py dims "$RUNS/smd_dims" "$RUNS/smd_wra" | tee "$OUT/table_dims.txt" ;;
  smd_sens) have smd_sens "$1" || return 0; have smd_wra "$1" || return 0
    say "Hyperparameter sensitivity (supplement Tables tau and sens)"
    cd "$ROOT/experiments/continuous"
    $PY summarize_sweeps.py tau "$RUNS/smd_sens" "$RUNS/smd_wra" | tee "$OUT/table_tau.txt"
    $PY summarize_sweeps.py sens "$RUNS/smd_sens" "$RUNS/smd_wra" | tee "$OUT/table_sens.txt" ;;
  greybox) have greybox "$1" || return 0
    say "Grey-box (Figs. vary_dy and vary_dy_ablation, supplement Table greybox_stats)"
    cd "$ROOT/experiments/continuous"
    $PY plot_vary_dy.py "$RUNS/greybox" --out "$OUT/plot_vary_dy.pdf"
    $PY plot_vary_dy.py "$RUNS/greybox" --ablation --out "$OUT/plot_vary_dy_ablation.pdf"
    $PY table_greybox_stats.py "$RUNS/greybox" --total-hypotheses $NTESTS -o "$OUT/table_greybox_stats.tex" ;;
  greybox_alt) have greybox_alt "$1" || return 0
    say "Grey-box vs. alternating baseline (Fig. vary_dy_alt)"
    cd "$ROOT/experiments/continuous"
    $PY plot_vary_dy_alt.py "$RUNS/greybox_alt" --out "$OUT/plot_vary_dy_alt.pdf" ;;
  greybox_tau) have greybox_tau "$1" || return 0
    say "Grey-box ranking correlation over iterations (supplement Fig. ranking_tau)"
    cd "$ROOT/experiments/continuous"
    $PY plot_ranking_tau_vary_dy.py --replot --data-dir "$RUNS/greybox_tau" \
      --out "$OUT/plot_ranking_tau_vary_dy.pdf" ;;
  mixed_vary_k) have mixed_vary_k "$1" || return 0
    say "Mixed-categorical, varying K (Fig. vary_k, supplement Table mixed_stats)"
    cd "$ROOT/experiments/mixed_categorical"
    $PY plot_vary_k.py "$RUNS/mixed_vary_k" --out "$OUT/plot_vary_k.pdf"
    $PY table_vary_k_stats.py "$RUNS/mixed_vary_k" --budget-cap 5000000 \
      --total-hypotheses $NTESTS -o "$OUT/table_mixed_stats.tex" ;;
  mixed_vary_alpha) have mixed_vary_alpha "$1" || return 0
    say "Mixed-categorical, varying a (Fig. alpha_compare, supplement Table varied_mixed_interaction)"
    cd "$ROOT/experiments/mixed_categorical"
    $PY plot_vary_k_alpha_compare.py "$RUNS/mixed_vary_alpha" --out "$OUT/plot_alpha_compare.pdf"
    $PY table_alpha_stats.py "$RUNS/mixed_vary_alpha" --budget-cap 5000000 \
      --total-hypotheses $NTESTS -o "$OUT/table_alpha_stats.tex" ;;
  mixed_ablation) have mixed_ablation "$1" || return 0
    say "Mixed-categorical ablation (Fig. vary_k_bilevel_ablation)"
    cd "$ROOT/experiments/mixed_categorical"
    $PY plot_vary_k_bilevel_ablation.py "$RUNS/mixed_ablation" \
      --out "$OUT/plot_vary_k_bilevel_ablation.pdf" ;;
  mixed_diagnostic)
    say "Lower-level trajectories within one generation (Fig. ura_diagnostic)"
    cd "$ROOT/experiments/mixed_categorical"
    $PY plot_ura_diagnostic.py --config config/asng_5_5_k5_warm_earlystop.yaml --seed 5 \
      --warmup-iters 3 --cat-k 5 --generations 80 --cmax-values 1,5,10,20 \
      --out "$OUT/plot_ura_diagnostic.pdf" ;;
  fidelity)
    say "Ranking fidelity (Table fidelity_smd, supplement Tables fidelity_gb and fidelity_mc)"
    local dirs=()
    for d in smd_wra greybox mixed_fidelity; do [ -d "$RUNS/$d" ] && dirs+=("$RUNS/$d"); done
    [ ${#dirs[@]} -gt 0 ] || { echo "skip fidelity: no runs"; return 0; }
    cd "$ROOT/experiments/fidelity"
    $PY summarize.py "${dirs[@]}" --out "$OUT/fidelity_summary.csv" | tee "$OUT/table_fidelity.txt" ;;
  safeguard) have safeguard "$1" || return 0
    say "Early-stopping safeguard (Table safeguard)"
    cd "$ROOT/experiments/fidelity"
    $PY summarize_safeguard.py "$RUNS/safeguard" --csv "$OUT/safeguard_runs.csv" \
      | tee "$OUT/table_safeguard.txt" ;;
  ar_coating) have ar_coating "$1" || return 0
    say "Anti-reflective coating, N=5 (Table ar_coating, Fig. ar_coating)"
    cd "$ROOT/experiments/ar_coating"
    $PY summarize.py "$RUNS/ar_coating" | tee "$OUT/table_ar_coating.txt"
    $PY plot_ar_coating.py "$RUNS/ar_coating" --out "$OUT/plot_ar_coating.pdf" ;;
  ar_coating_n10) have ar_coating_n10 "$1" || return 0
    say "Anti-reflective coating, N=10 (Table ar_coating_n10)"
    cd "$ROOT/experiments/ar_coating"
    $PY summarize.py "$RUNS/ar_coating_n10" | tee "$OUT/table_ar_coating_n10.txt" ;;
  *) echo "unknown experiment: $1" >&2; exit 2 ;;
  esac
  cd "$ROOT"
}

status=0
for e in ${@:-$ALL}; do
  ( analyze "$e" ) || { echo "FAILED: analysis of $e" >&2; status=1; }
done
exit $status
