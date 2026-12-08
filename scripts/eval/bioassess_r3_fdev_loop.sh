#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# Round-3 French development references (amendment §3, §8 step 5; rulings part 3, P3-1), seed 0, CPU only.
# * One worker = one CPU job of 4 threads under `nice -n 10` (lead CPU rules of 2026-12-08).
# * Each pass is one process that stops between units after MAX_MIN minutes (exit 3) and is killed at 115 minutes
#   (`timeout -k 120`), so every process stays under the 2-hour limit. A killed unit leaves no file and is redone.
# * The worker reruns until its model list is done (exit 0), up to MAX_CHUNKS passes. Any other exit code stops it.
# * Every pass names the code-pin entry; the runner refuses if any pinned file changed (ftrack.assert_codepin).
# Usage (detached by the caller with setsid nohup):
#   bioassess_r3_fdev_loop.sh <worker> <codepin_sha256> <track> <model,model,...> [MAX_MIN] [targets]
set -u
W="$1"; SHA="$2"; TRACK="$3"; MODELS="$4"; MAX_MIN="${5:-60}"; TARGETS="${6:-}"
REPO=/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM
PY=/home/bcheng/miniconda3/envs/sentinel2/bin/python
S="$REPO/scripts/eval/bioassess_f_fdev.py"
LOGDIR="${SENTINEL_RUNS:-/home/bcheng/STOCKHOLM/sentinel_runs}/bioassess/round3/fdev_r3"
MAX_CHUNKS="${MAX_CHUNKS:-40}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""
mkdir -p "$LOGDIR"
cd "$REPO" || exit 1
TARG=()
[ -n "$TARGETS" ] && TARG=(--targets "$TARGETS")
echo "$(date -Is) $W start pid $$ track $TRACK models $MODELS max_min $MAX_MIN codepin ${SHA:0:12}" >> "$LOGDIR/loop.log"
for i in $(seq 1 "$MAX_CHUNKS"); do
  echo "$(date -Is) $W pass $i start" >> "$LOGDIR/loop.log"
  timeout -k 120 $(( 115 * 60 )) nice -n 10 "$PY" -B "$S" refs --track "$TRACK" --models "$MODELS" "${TARG[@]}" \
    --threads 4 --max-minutes "$MAX_MIN" --codepin-sha "$SHA" >> "$LOGDIR/$W.log" 2>&1
  rc=$?
  echo "$(date -Is) $W pass $i exit $rc" >> "$LOGDIR/loop.log"
  [ "$rc" -eq 0 ] && { echo "$(date -Is) $W done" >> "$LOGDIR/loop.log"; exit 0; }
  [ "$rc" -ne 3 ] && { echo "$(date -Is) $W stopped on exit $rc; report to the lead" >> "$LOGDIR/loop.log"; exit "$rc"; }
done
echo "$(date -Is) $W MAX_CHUNKS reached; report to the lead" >> "$LOGDIR/loop.log"
exit 5
