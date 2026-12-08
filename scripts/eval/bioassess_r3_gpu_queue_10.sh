#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# M5 round-3 GPU queue under addendum_10 (pinned launcher). M5 keeps to GPUs 1, 3 and 4 (lead, 2026-12-08), so at most
# three M5 GPU loops run at once. A lane starts when the French inputs design exists and fewer than three M5 GPU loops
# (`bioassess_r3_ma_loop.sh`, `bioassess_r3_fma_loop.sh`) are running. Lanes, in order:
#   A. #7 `ma_zs` on the F-Z pool (UK allowed rows; one fit, `all`); its French predictions follow G4;
#   B. #10 `ma_zs_inv`, the same;
#   C. the timing runs on UK rows (§9.1) of #1, #2, #3, #4' and #9, two epochs each, one after the other.
# No fit prints a validation number. Usage (detached with setsid nohup): bioassess_r3_gpu_queue_10.sh <codepin_sha256>
set -u
SHA="$1"
REPO=/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM
FMA="$REPO/scripts/eval/bioassess_r3_fma_loop.sh"
RUNS="${SENTINEL_RUNS:-/home/bcheng/STOCKHOLM/sentinel_runs}"
FL="$RUNS/bioassess/round3/fdev_r3/loop.log"
DESIGN="$RUNS/bioassess/f_track/fdev_r3/design_inputs.pkl"
mkdir -p "$RUNS/bioassess/round3/fdev_r3"
cd "$REPO" || exit 1
echo "$(date -Is) gpu_queue_10 start pid $$ codepin ${SHA:0:12}" >> "$FL"

slot() {   # wait for the design and for a free M5 GPU lane
  until [ -f "$DESIGN" ]; do sleep 60; done
  while [ "$(pgrep -fc '[b]ioassess_r3_(ma|fma)_loop.sh')" -ge 3 ]; do sleep 60; done
}

slot; setsid nohup bash "$FMA" fz7 "$SHA" F-Z ma_zs "" 100 > /dev/null 2>&1 < /dev/null &
sleep 120
slot; setsid nohup bash "$FMA" fz10 "$SHA" F-Z ma_zs_inv "" 100 > /dev/null 2>&1 < /dev/null &
sleep 120
slot
for r in ma_inv ma_full ma_full_rc ma_full_noattn ma_full_st; do
  bash "$FMA" "t_$r" "$SHA" F-A "$r" "" 100 2
done
echo "$(date -Is) gpu_queue_10 lanes launched; timing runs done" >> "$FL"
