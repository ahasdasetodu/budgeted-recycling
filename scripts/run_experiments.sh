#!/usr/bin/env bash
# Every experiment behind docs/cl_idea.tex, as a pool of jobs; then all figures and tables (scripts/make_figures.py).
#
#   bash scripts/run_experiments.sh [workers]         tail -f results/logs/progress.log
#   DRY=1 bash scripts/run_experiments.sh             list the jobs and which would run
#
# One job = one CSV, results/runs/<experiment>/<...>.csv, with its log at results/logs/<experiment>/<...>.log:
#   x1_pair       one task pair: re-route vs delete (run_pair.py), per seed
#   x2_damage     predicted vs measured damage at larger tau, and the lifetime budget (width 1)
#   x3_width      every method at trunk widths 1, 1/2, 1/4, 1/8:  <method>/w<width>_s<seed>
#   x3_tradeoff   ACC vs BWT at width 1/4: GPM energy sweep, merge tau sweep, lifetime budget
# Jobs whose CSV exists are skipped, so rerunning resumes; delete a CSV to rerun its job. Longest jobs first.
set -uo pipefail
cd "$(dirname "$0")/.."
P=${1:-5}
RS="scripts/run_sequence.py --n-tasks 20"
mkdir -p results/logs
JOBS=$(mktemp)
add() { echo "$1 $2" >> "$JOBS"; }        # name (path under runs/, no .csv), command

for W in 1 0.5 0.25 0.125; do
  for s in 0 1 2; do
    D=""; [ "$W" = 1 ] && D="--diag"
    add x3_width/eidetic/w${W}_s$s   "$RS --method eidetic --width $W --seeds $s --margin 0.02"
    add x3_width/merge/w${W}_s$s     "$RS --method merge --width $W --seeds $s --tau 3e-4 --refresh-current $D"
    add x3_width/merge_cur/w${W}_s$s "$RS --method merge --width $W --seeds $s --tau 3e-4 --refresh-current --free-current-only"
    add x3_width/clnp/w${W}_s$s      "$RS --method clnp --width $W --seeds $s --l1w 1e-5"
    add x3_width/ewc/w${W}_s$s       "$RS --method ewc --width $W --seeds $s --lam 10 100 1000"
    [ "$W" != 1 ] && add x3_width/gpm/w${W}_s$s "$RS --method gpm --width $W --seeds $s --energy 0.97"
  done
done
add x3_width/gpm/w1_all "$RS --method gpm --seeds 0 1 2 --energy 0.97"
for s in 0 1 2; do
  add x2_damage/tau1e-3_s$s  "$RS --method merge --seeds $s --tau 1e-3 --refresh-current --diag"
  add x2_damage/tau3e-3_s$s  "$RS --method merge --seeds $s --tau 3e-3 --refresh-current --diag"
  add x2_damage/lifetime_s$s "$RS --method merge --seeds $s --tau 1e-3 --budget group --gamma 0.8 --diag"
  add x1_pair/s$s            "scripts/run_pair.py --seeds $s"
  add x3_tradeoff/gpm/w0.25_s$s        "$RS --method gpm --width 0.25 --seeds $s --energy 0.9 0.95 0.99 0.995"
  add x3_tradeoff/merge/w0.25_s$s      "$RS --method merge --width 0.25 --seeds $s --tau 1e-3 3e-3 --refresh-current"
  add x3_tradeoff/merge_life/w0.25_s$s "$RS --method merge --width 0.25 --seeds $s --tau 1e-3 --budget group --gamma 0.8"
done
add x1_pair/clnp_fine "scripts/run_pair.py --seeds 0 1 --parts clnp"

if [ "${DRY:-0}" = 1 ]; then
  while read -r name cmd; do
    [ -f "results/runs/$name.csv" ] && echo "skip $name" || echo "RUN  $name: $cmd"
  done < "$JOBS"
  rm -f "$JOBS"; exit 0
fi

run_job() {   # $1 = name, rest = command; skipped if its CSV exists
  local name=$1; shift; local cmd="$*" csv=results/runs/$name.csv log=results/logs/$name.log
  [ -f "$csv" ] && { echo "$(date +%T) skip  $name"; return; }
  mkdir -p "$(dirname "$csv")" "$(dirname "$log")"
  echo "$(date +%T) start $name"
  local t0=$SECONDS
  if .venv/bin/python -u $cmd --out "$csv" > "$log" 2>&1; then
    echo "$(date +%T) done  $name ($((SECONDS - t0))s) $(grep -hoE 'ACC [0-9.]+' "$log" | tail -1)"
  else
    echo "$(date +%T) FAIL  $name (see $log)"; rm -f "$csv"
  fi
}
export -f run_job
LOG=results/logs/progress.log
echo "$(date +%T) $(wc -l < "$JOBS") jobs, $P workers" >> $LOG
nohup bash -c "xargs -L1 -P $P bash -c 'run_job \"\$@\"' _ < '$JOBS'; rm -f '$JOBS'; echo \"\$(date +%T) jobs done, making figures\"; \
  .venv/bin/python scripts/make_figures.py > results/logs/figures.log 2>&1 && echo \"\$(date +%T) ALL DONE\" || \
  echo \"\$(date +%T) figures FAILED (see results/logs/figures.log)\"" >> $LOG 2>&1 &
echo "pool pid $!, progress: $(pwd)/$LOG"
