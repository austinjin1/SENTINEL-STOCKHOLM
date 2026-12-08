#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# Round-3 BioSet-MA development fits on the UK design (#7 ma_zs, #10 ma_zs_inv), seed 0. This is a GPU job, run
# under the lead's ruling of 2026-12-08: GPUs 1-5 were idle and may be borrowed, besides the home GPUs 6-7.
# * Each pass is one process through the GPU lock helper (sentinel.core.gpu, --min-free-mb 9000). It stops at a
#   chunk boundary after 100 min (exit 3) and is killed at 115 min. The fit resumes from its saved state.
# * Every python process has 4 threads (lead CPU rule).
# * B2: the fit prints no inner-validation number, and its pseudo-test predictions are never scored.
# Usage: bioassess_r3_ma_loop.sh <worker> <codepin_sha256> <recipe> "<area>,<area>,..." <chunk_epochs>
set -u
W="$1"; SHA="$2"; RECIPE="$3"; AREAS="$4"; CHUNK="$5"
REPO=/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM
PY=/home/bcheng/miniconda3/envs/sentinel2/bin/python
S="$REPO/scripts/eval/bioassess_f_ukdev.py"
LOGDIR="${SENTINEL_RUNS:-/home/bcheng/STOCKHOLM/sentinel_runs}/bioassess/round3/ukdev_r3"
MAX_CHUNKS="${MAX_CHUNKS:-30}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export SENTINEL_GPUS="${SENTINEL_GPUS:-1,2,3,4,5,6,7}"
mkdir -p "$LOGDIR"
cd "$REPO" || exit 1
echo "$(date -Is) $W start pid $$ recipe $RECIPE chunk_epochs $CHUNK codepin ${SHA:0:12} areas $AREAS" >> "$LOGDIR/loop.log"
for i in $(seq 1 "$MAX_CHUNKS"); do
  echo "$(date -Is) $W pass $i start" >> "$LOGDIR/loop.log"
  timeout -k 120 $(( 115 * 60 )) "$PY" -B -m sentinel.core.gpu --name "m5_${RECIPE}_${W}" --min-free-mb 9000 -- \
    "$PY" -B "$S" ma --recipe "$RECIPE" --areas "$AREAS" --chunk-epochs "$CHUNK" --threads 4 --max-minutes 100 \
    --codepin-sha "$SHA" >> "$LOGDIR/$W.log" 2>&1
  rc=$?
  echo "$(date -Is) $W pass $i exit $rc" >> "$LOGDIR/loop.log"
  [ "$rc" -eq 0 ] && { echo "$(date -Is) $W done" >> "$LOGDIR/loop.log"; exit 0; }
  [ "$rc" -ne 3 ] && { echo "$(date -Is) $W stopped on exit $rc; report to the lead" >> "$LOGDIR/loop.log"; exit "$rc"; }
done
echo "$(date -Is) $W MAX_CHUNKS reached; report to the lead" >> "$LOGDIR/loop.log"
exit 5
