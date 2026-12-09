#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# The A1 rebuild under addendum_17 (lead rulings A1-A1d of 2026-12-08). Counts and inputs only: no label is read and
# nothing is fitted. Each step is one process at `nice -n 10` with 4 threads under `timeout -k 120`, and names the code
# pin. In order:
#   1. the inputs design again (`design --form inputs`): French operations with an eligible method code only, the
#      token "unknown" for code 0, and the codes file's sha256 recorded as the design's provenance. A labelled design
#      built from the old inputs is removed;
#   2. G3 again (`bioassess_f_g3.py`): test keys that are §3 operations only (A1d);
#   3. the split again (`bioassess_f_g4.py split`, its pinned builder) and the power file (`power`, the stamped rule
#      applied mechanically, with the realised family size).
# The superseded G3 counts, split and power file are kept in round3/g4/ for the record. The split and power files are
# stamped files (0444): each is made writable only for its own builder and read-only again, for the lead's G4 re-stamp.
# Usage (detached by the caller with setsid nohup): bioassess_r3_rebuild_17.sh <codepin_sha256>
set -u
SHA="$1"
REPO=/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM
PY=/home/bcheng/miniconda3/envs/sentinel2/bin/python
RUNS="${SENTINEL_RUNS:-/home/bcheng/STOCKHOLM/sentinel_runs}"
FL="$RUNS/bioassess/round3/fdev_r3/loop.log"
LOG="$RUNS/bioassess/round3/fdev_r3/rebuild_17.log"
G4D="$RUNS/bioassess/round3/g4"
cd "$REPO" || exit 1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""
step() { echo "$(date -Is) rebuild_17 $1" >> "$FL"; shift; timeout -k 120 6900 nice -n 10 "$@" >> "$LOG" 2>&1 \
         || { echo "$(date -Is) rebuild_17 FAILED: $*; report to the lead" >> "$FL"; exit 1; }; }
SPLIT=docs/preregistration/bioassess_f_split.json
POWER=docs/preregistration/power_f_v1.json
echo "$(date -Is) rebuild_17 start pid $$ codepin ${SHA:0:12}" >> "$FL"
mkdir -p "$G4D"
[ -e "$G4D/g3_counts_pre_a17.json" ] || cp -p "$RUNS/bioassess/round3/g3/g3_counts.json" "$G4D/g3_counts_pre_a17.json"
[ -e "$G4D/split_pre_a17.json" ] || cp -p "$SPLIT" "$G4D/split_pre_a17.json"
[ -e "$G4D/power_f_v1_a14_pre_a17.json" ] || cp -p "$POWER" "$G4D/power_f_v1_a14_pre_a17.json"
step "design inputs" "$PY" -B scripts/eval/bioassess_f_fdev.py design --form inputs --codepin-sha "$SHA"
step "G3" "$PY" -I -B scripts/eval/bioassess_f_g3.py --codepin-sha "$SHA"
chmod u+w "$SPLIT"
step "split" "$PY" -B scripts/eval/bioassess_f_g4.py split --codepin-sha "$SHA"
chmod 444 "$SPLIT"
chmod u+w "$POWER"
step "power" "$PY" -B scripts/eval/bioassess_f_g4.py power --codepin-sha "$SHA"
chmod 444 "$POWER"
echo "$(date -Is) rebuild_17 done: design inputs, G3, split and power re-derived; for the reviewer's re-check and the G4 re-stamp" >> "$FL"
