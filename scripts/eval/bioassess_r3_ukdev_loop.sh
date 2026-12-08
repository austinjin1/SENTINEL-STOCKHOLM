#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# Round-3 UK-design comparator development (amendment §3; rulings part 3, P3-1), seed 0, CPU only.
#
# * One worker = one CPU job of 4 threads, run under `nice -n 10`. Lead CPU rules of 2026-12-08: 4 threads per
#   python process; at most 2 concurrent M5 CPU-only jobs while the host load is above 60 (the step-C pull included).
# * Each pass is one process that stops between units after MAX_MIN minutes (exit 3). It is killed after KILL_MIN
#   minutes (default 115, under the 2-hour limit). Lead ruling M-4 (2026-12-08, row 16cb265461d0): the UK tuned-GBM
#   worker x2 may run a CPU process for up to 3 h (KILL_MIN=175 with the 2-minute grace), because one tuned `_2a`
#   unit takes about 100 minutes and cannot checkpoint mid-unit. A killed unit leaves no file and is redone.
# * The worker reruns until its model list is done (exit 0), up to MAX_CHUNKS passes. Any other exit code stops it.
# * Every pass names the code-pin entry; the runner refuses if any pinned file changed (ftrack.assert_codepin).
#
# Usage (detached by the caller with setsid nohup):
#   bioassess_r3_ukdev_loop.sh <worker> <codepin_sha256> <model,model,...> [MAX_MIN]
set -u
W="$1"; SHA="$2"; MODELS="$3"; MAX_MIN="${4:-60}"
REPO=/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM
PY=/home/bcheng/miniconda3/envs/sentinel2/bin/python
S="$REPO/scripts/eval/bioassess_f_ukdev.py"
LOGDIR="${SENTINEL_RUNS:-/home/bcheng/STOCKHOLM/sentinel_runs}/bioassess/round3/ukdev_r3"
MAX_CHUNKS="${MAX_CHUNKS:-40}"
KILL_MIN="${KILL_MIN:-115}"
[ "$KILL_MIN" -le 175 ] || { echo "KILL_MIN $KILL_MIN exceeds the 3-hour CPU bound (M-4)" >&2; exit 2; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""
mkdir -p "$LOGDIR"
cd "$REPO" || exit 1

echo "$(date -Is) $W start pid $$ models $MODELS max_min $MAX_MIN kill_min $KILL_MIN codepin ${SHA:0:12}" >> "$LOGDIR/loop.log"
for i in $(seq 1 "$MAX_CHUNKS"); do
  echo "$(date -Is) $W pass $i start" >> "$LOGDIR/loop.log"
  timeout -k 120 $(( KILL_MIN * 60 )) nice -n 10 "$PY" -B "$S" refs --models "$MODELS" --threads 4 --max-minutes "$MAX_MIN" \
    --codepin-sha "$SHA" >> "$LOGDIR/$W.log" 2>&1
  rc=$?
  echo "$(date -Is) $W pass $i exit $rc" >> "$LOGDIR/loop.log"
  [ "$rc" -eq 0 ] && { echo "$(date -Is) $W done" >> "$LOGDIR/loop.log"; exit 0; }
  [ "$rc" -ne 3 ] && { echo "$(date -Is) $W stopped on exit $rc; report to the lead" >> "$LOGDIR/loop.log"; exit "$rc"; }
done
echo "$(date -Is) $W MAX_CHUNKS reached; report to the lead" >> "$LOGDIR/loop.log"
exit 5
