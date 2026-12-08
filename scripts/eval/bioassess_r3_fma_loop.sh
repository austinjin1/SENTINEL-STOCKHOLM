#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# Round-3 BioSet-MA fits on the French development design (addendum_10), seed 0, GPU. Lead rulings of 2026-12-08:
# M5 keeps to GPUs 1, 3 and 4 (2 and 5 are reserved for M2).
# * Each pass is one process through the GPU lock helper (sentinel.core.gpu, --min-free-mb 9000). It stops at a
#   chunk boundary after 100 min (exit 3) and is killed at 115 min (`timeout -k 120`). The fit resumes from its saved
#   state. Every python process has 4 threads.
# * The fit prints no inner-validation number and no epoch count; its predictions are never scored here.
# * TIME_ONLY > 0: the timing run on UK rows that fixes a configuration's chunk length (§9.1); no prediction.
# Usage: bioassess_r3_fma_loop.sh <worker> <codepin_sha256> <track F-Z|F-A> <recipe> "<unit,unit|>" <chunk> [TIME_ONLY]
set -u
W="$1"; SHA="$2"; TRACK="$3"; RECIPE="$4"; UNITS="$5"; CHUNK="$6"; TIME_ONLY="${7:-0}"
REPO=/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM
PY=/home/bcheng/miniconda3/envs/sentinel2/bin/python
S="$REPO/scripts/eval/bioassess_f_fdev.py"
LOGDIR="${SENTINEL_RUNS:-/home/bcheng/STOCKHOLM/sentinel_runs}/bioassess/round3/fdev_r3"
MAX_CHUNKS="${MAX_CHUNKS:-30}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export SENTINEL_GPUS="${SENTINEL_GPUS:-1,3,4}"
mkdir -p "$LOGDIR"
cd "$REPO" || exit 1
U=()
[ -n "$UNITS" ] && U=(--units "$UNITS")
echo "$(date -Is) $W start pid $$ track $TRACK recipe $RECIPE chunk_epochs $CHUNK time_only $TIME_ONLY codepin ${SHA:0:12}" \
  >> "$LOGDIR/loop.log"
for i in $(seq 1 "$MAX_CHUNKS"); do
  echo "$(date -Is) $W pass $i start" >> "$LOGDIR/loop.log"
  timeout -k 120 $(( 115 * 60 )) "$PY" -B -m sentinel.core.gpu --name "m5_f_${RECIPE}_${W}" --min-free-mb 9000 -- \
    "$PY" -B "$S" ma --track "$TRACK" --recipe "$RECIPE" "${U[@]}" --chunk-epochs "$CHUNK" --time-only "$TIME_ONLY" \
    --threads 4 --max-minutes 100 --codepin-sha "$SHA" >> "$LOGDIR/$W.log" 2>&1
  rc=$?
  echo "$(date -Is) $W pass $i exit $rc" >> "$LOGDIR/loop.log"
  [ "$rc" -eq 0 ] && { echo "$(date -Is) $W done" >> "$LOGDIR/loop.log"; exit 0; }
  [ "$rc" -ne 3 ] && { echo "$(date -Is) $W stopped on exit $rc; report to the lead" >> "$LOGDIR/loop.log"; exit "$rc"; }
done
echo "$(date -Is) $W MAX_CHUNKS reached; report to the lead" >> "$LOGDIR/loop.log"
exit 5
