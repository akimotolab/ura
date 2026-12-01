#!/usr/bin/env bash
# Run a job list in parallel, one single-threaded process per job.
#
#   scripts/run_jobs.sh JOBS.tsv [N_PARALLEL] [STATE_DIR]
#
# JOBS.tsv has one "<job_id>\t<shell command run from the repository root>" per
# line (see scripts/make_jobs.py). N_PARALLEL defaults to the number of CPUs.
# STATE_DIR (default runs/.state/<name of JOBS.tsv>) holds done/<id> markers
# (elapsed seconds), logs/<id>.log and failed.txt. Re-running skips finished
# jobs, so an interrupted campaign resumes where it stopped.
set -u
cd "$(dirname "$0")/.."
JOBS=$1
N=${2:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || nproc)}
STATE=${3:-runs/.state/$(basename "$JOBS" .tsv)}
export STATE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$STATE/done" "$STATE/logs"
rm -f "$STATE/failed.txt"
run_one() {
  id=$(cut -f1 <<<"$1"); cmd=$(cut -f2- <<<"$1")
  [ -e "$STATE/done/$id" ] && exit 0
  start=$(date +%s)
  if (eval "$cmd") >"$STATE/logs/$id.log" 2>&1; then
    echo "$(( $(date +%s) - start ))" > "$STATE/done/$id"
  else
    echo "FAILED $id" >> "$STATE/failed.txt"
  fi
}
export -f run_one
total=$(wc -l < "$JOBS")
echo "$(date '+%F %T') running $total jobs from $JOBS on $N processes (state: $STATE)"
tr '\n' '\0' < "$JOBS" | xargs -0 -P "$N" -I{} bash -c 'run_one "$@"' _ {}
done_n=$(ls "$STATE/done" | wc -l)
if [ -s "$STATE/failed.txt" ]; then
  echo "$(date '+%F %T') $done_n/$total done; failures listed in $STATE/failed.txt" >&2
  exit 1
fi
echo "$(date '+%F %T') $done_n/$total done"
