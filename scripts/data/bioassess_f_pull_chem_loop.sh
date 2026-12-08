#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# M5-F step C driver (round-3 lead rulings 2026-12-07, M5 "NOW").
#
# Runs scripts/data/bioassess_f_pull_chem.py in chunks of at most 100 minutes. It stops when:
#   * the pull completes (exit 0), and only then runs the G3 counts script once;
#   * a gate or an HTTP error stops the pull (exit 4);
#   * MAX_CHUNKS chunks have run. This is the stopping rule; no unbounded loop.
#
# Each chunk is its own process, inside the 2-hour job rule. The caller detaches this script (setsid nohup). Logs
# go to $SENTINEL_RUNS/bioassess/round3/chem_pull/.
set -u
REPO=/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM
PY=/home/bcheng/miniconda3/envs/sentinel2/bin/python
LOGDIR="${SENTINEL_RUNS:-/home/bcheng/STOCKHOLM/sentinel_runs}/bioassess/round3/chem_pull"
MAX_CHUNKS="${MAX_CHUNKS:-12}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$LOGDIR"
cd /tmp || exit 1
echo "$(date -Is) loop start pid $$ max_chunks $MAX_CHUNKS" >> "$LOGDIR/loop.log"
for i in $(seq 1 "$MAX_CHUNKS"); do
  echo "$(date -Is) chunk $i start" >> "$LOGDIR/loop.log"
  "$PY" -I -B "$REPO/scripts/data/bioassess_f_pull_chem.py" --max-minutes 100 \
      >> "$LOGDIR/chunk_$(printf %02d "$i").log" 2>&1
  rc=$?
  echo "$(date -Is) chunk $i exit $rc" >> "$LOGDIR/loop.log"
  if [ "$rc" -eq 0 ]; then
    echo "$(date -Is) step C complete; running G3 counts" >> "$LOGDIR/loop.log"
    "$PY" -I -B "$REPO/scripts/eval/bioassess_f_g3.py" >> "$LOGDIR/g3.log" 2>&1
    echo "$(date -Is) G3 exit $?" >> "$LOGDIR/loop.log"
    exit 0
  elif [ "$rc" -ne 3 ]; then
    echo "$(date -Is) STOPPED with exit $rc; see the chunk log; report to the lead" >> "$LOGDIR/loop.log"
    exit "$rc"
  fi
done
echo "$(date -Is) MAX_CHUNKS=$MAX_CHUNKS reached without completion; report to the lead" >> "$LOGDIR/loop.log"
exit 5
