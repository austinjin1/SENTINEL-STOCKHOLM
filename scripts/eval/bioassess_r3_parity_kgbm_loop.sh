#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# Driver for the round-3 parity check K-GBM (scripts/eval/bioassess_r3_parity_kgbm.py). This is a post-hoc,
# descriptive check on the spent M5-X development design (lead rulings 2026-12-07, M5 "NOW").
#
# * Three worker loops, each one CPU job of 6 threads. With the step-C pull that makes at most 4 concurrent M5 CPU
#   jobs (A8).
# * Each worker reruns its chunk (<= 100 min) until its targets are done, up to MAX_CHUNKS. This is the stopping rule.
# * `score --log` runs once, and only if all three workers finished.
#
# Detached by the caller (setsid nohup). Logs go to $SENTINEL_RUNS/bioassess/round3/kgbm/.
set -u
REPO=/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM
PY=/home/bcheng/miniconda3/envs/sentinel2/bin/python
S="$REPO/scripts/eval/bioassess_r3_parity_kgbm.py"
LOGDIR="${SENTINEL_RUNS:-/home/bcheng/STOCKHOLM/sentinel_runs}/bioassess/round3/kgbm"
MAX_CHUNKS="${MAX_CHUNKS:-6}"
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
mkdir -p "$LOGDIR"
cd /tmp || exit 1

worker() {
  local name="$1" targets="$2" i rc
  for i in $(seq 1 "$MAX_CHUNKS"); do
    echo "$(date -Is) $name chunk $i start" >> "$LOGDIR/loop.log"
    "$PY" -B "$S" work --targets "$targets" --max-minutes 100 --n-jobs 6 >> "$LOGDIR/$name.log" 2>&1
    rc=$?
    echo "$(date -Is) $name chunk $i exit $rc" >> "$LOGDIR/loop.log"
    [ "$rc" -eq 0 ] && return 0
    [ "$rc" -ne 3 ] && return "$rc"
  done
  return 5
}

echo "$(date -Is) parity loop start pid $$" >> "$LOGDIR/loop.log"
worker w1 "X-U:uk_ph,X-U:uk_log10_cond25_us_cm,X-L:ph_lab,X-L:log10_tp_ug_l" & p1=$!
worker w2 "X-U:uk_log10_chloride_mg_l,X-U:uk_log10_orthop_mg_l,X-L:log10_tn_mg_l,X-L:log10_cond_us_cm" & p2=$!
worker w3 "X-U:uk_log10_nh4n_mg_l,X-U:uk_log10_nitrate_mg_l,X-L:log10_chloride_mg_l,X-L:log10_turbidity_ntu" & p3=$!
wait "$p1"; r1=$?; wait "$p2"; r2=$?; wait "$p3"; r3=$?
echo "$(date -Is) workers exit $r1 $r2 $r3" >> "$LOGDIR/loop.log"
if [ "$r1" -eq 0 ] && [ "$r2" -eq 0 ] && [ "$r3" -eq 0 ]; then
  "$PY" -B "$S" score --log >> "$LOGDIR/score.log" 2>&1
  echo "$(date -Is) score exit $?" >> "$LOGDIR/loop.log"
else
  echo "$(date -Is) not scored: a worker did not finish; report to the lead" >> "$LOGDIR/loop.log"
fi
