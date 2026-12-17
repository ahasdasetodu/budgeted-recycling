#!/usr/bin/env bash
# Every experiment behind docs/cl_idea.tex, as a pool of jobs; then all figures and tables (scripts/make_figures.py).
#
#   bash scripts/run_experiments.sh <final|review|pilot|all> [workers]     tail -f results/progress.log
#   DRY=1 bash scripts/run_experiments.sh all                                  list the jobs and which would run
#
#   final   X1-X3: one task pair (run_pair.py), predictability + lifetime budget, width sweep of every method
#   review  ACC vs BWT trade-off at width 1/4: GPM energy sweep, merge tau sweep, lifetime budget
#   pilot   one forgetting budget split between merging and projection (method split), width 1/4, seed 0
#
# One job = one CSV (results/final/<name>.csv or results/pilot/<name>.csv) with its log in logs/<name>.log. Jobs
# whose CSV exists are skipped, so rerunning resumes; delete a CSV to rerun its job. Longest jobs first.
set -uo pipefail
cd "$(dirname "$0")/.."
SET=${1:?usage: run_experiments.sh <final|review|pilot|all> [workers]}
P=${2:-5}
RS="scripts/run_sequence.py --n-tasks 20"
JOBS=results/jobs_$SET.txt
mkdir -p results/final/logs results/pilot/logs
: > "$JOBS"
add() { echo "$1 $2 $3" | sed "s/ *$//" >> "$JOBS"; }        # out-dir, name, command

if [ "$SET" = final ] || [ "$SET" = all ]; then
  F=results/final
  for W in 1 0.5 0.25 0.125; do
    for s in 0 1 2; do
      D=""; [ "$W" = 1 ] && D="--diag"
      add $F x3_eidetic_w${W}_s$s "$RS --method eidetic --width $W --seeds $s --margin 0.02"
      add $F x3_M_w${W}_s$s       "$RS --method merge --width $W --seeds $s --tau 3e-4 --refresh-current $D"
      add $F x3_Mcur_w${W}_s$s    "$RS --method merge --width $W --seeds $s --tau 3e-4 --refresh-current --free-current-only"
      add $F x3_clnp_w${W}_s$s    "$RS --method clnp --width $W --seeds $s --l1w 1e-5"
      add $F x3_ewc_w${W}_s$s     "$RS --method ewc --width $W --seeds $s --lam 10 100 1000"
      [ "$W" != 1 ] && add $F x3_gpm_w${W}_s$s "$RS --method gpm --width $W --seeds $s --energy 0.97"
    done
  done
  add $F x3_gpm_w1_all "$RS --method gpm --seeds 0 1 2 --energy 0.97"
  for s in 0 1 2; do                     # X2: predictability at larger tau, and the lifetime budget
    add $F x2_tau1e-3_s$s "$RS --method merge --seeds $s --tau 1e-3 --refresh-current --diag"
    add $F x2_tau3e-3_s$s "$RS --method merge --seeds $s --tau 3e-3 --refresh-current --diag"
    add $F x2_life_s$s    "$RS --method merge --seeds $s --tau 1e-3 --budget group --gamma 0.8 --diag"
    add $F x1_pair_s$s    "scripts/run_pair.py --seeds $s"
  done
  add $F x1_clnpfine "scripts/run_pair.py --seeds 0 1 --parts clnp"
fi
if [ "$SET" = review ] || [ "$SET" = all ]; then
  F=results/final
  for s in 0 1 2; do
    add $F rv_gpm_w0.25_s$s  "$RS --method gpm --width 0.25 --seeds $s --energy 0.9 0.95 0.99 0.995"
    add $F rv_M_w0.25_s$s    "$RS --method merge --width 0.25 --seeds $s --tau 1e-3 3e-3 --refresh-current"
    add $F rv_life_w0.25_s$s "$RS --method merge --width 0.25 --seeds $s --tau 1e-3 --budget group --gamma 0.8"
  done
fi
if [ "$SET" = pilot ] || [ "$SET" = all ]; then
  add results/pilot split_w0.25 "$RS --method split --width 0.25 --seeds 0 --rho 0 0.25 0.5 0.75 1 --tau 1e-3 3e-3"
fi
[ -s "$JOBS" ] || { echo "unknown set '$SET' (final, review, pilot or all)"; exit 1; }
if [ "${DRY:-0}" = 1 ]; then                 # DRY=1 bash scripts/run_experiments.sh all: list jobs, run nothing
  while read -r out name cmd; do [ -f "$out/$name.csv" ] && echo "skip $name" || echo "RUN  $name: $cmd"; done < "$JOBS"
  rm -f "$JOBS"; exit 0
fi

run_job() {   # $1 = out dir, $2 = name, rest = command; skipped if its CSV exists
  local out=$1 name=$2; shift 2; local cmd="$*"
  [ -f "$out/$name.csv" ] && { echo "$(date +%T) skip  $name"; return; }
  echo "$(date +%T) start $name"
  local t0=$SECONDS
  if .venv/bin/python -u $cmd --out "$out/$name.csv" > "$out/logs/$name.log" 2>&1; then
    echo "$(date +%T) done  $name ($((SECONDS - t0))s) $(grep -hoE 'ACC [0-9.]+' "$out/logs/$name.log" | tail -1)"
  else
    echo "$(date +%T) FAIL  $name (see $out/logs/$name.log)"; rm -f "$out/$name.csv"
  fi
}
export -f run_job
LOG=results/progress.log
echo "$(date +%T) set $SET: $(wc -l < "$JOBS") jobs, $P workers" >> $LOG
nohup bash -c "xargs -L1 -P $P bash -c 'run_job \"\$@\"' _ < '$JOBS'; echo \"\$(date +%T) jobs done, making figures\"; \
  .venv/bin/python scripts/make_figures.py > results/figures.log 2>&1 && echo \"\$(date +%T) ALL DONE\" || \
  echo \"\$(date +%T) figures FAILED (see results/figures.log)\"" >> $LOG 2>&1 &
echo "pool pid $!, progress: $(pwd)/$LOG, per-job logs: results/{final,pilot}/logs/"
