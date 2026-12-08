#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# Driver for the round-3 MEMLM cost and fidelity probe (scripts/eval/bioassess_r3_memlm_probe.py; amendment R3-9;
# stamp rulings B8).
#
# One CPU job of 6 threads. Each unit is its own process, well inside the 2-hour rule. Targets run sequentially, and
# the driver stops at the first failure (no retries). After every target, `report --log` writes the counts-free cost
# and fidelity rows.
#
# Detached by the caller. Logs go to $SENTINEL_RUNS/bioassess/round3/memlm_probe/.
set -u
REPO=/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM
PY=/home/bcheng/miniconda3/envs/sentinel2/bin/python
S="$REPO/scripts/eval/bioassess_r3_memlm_probe.py"
LOG="${SENTINEL_RUNS:-/home/bcheng/STOCKHOLM/sentinel_runs}/bioassess/round3/memlm_probe/loop.log"
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
cd /tmp || exit 1
mkdir -p "$(dirname "$LOG")"
step() { echo "$(date -Is) $*" >> "$LOG"; "$PY" -B "$S" "$@" >> "$LOG" 2>&1 || { echo "$(date -Is) FAILED: $*" >> "$LOG"; exit 1; }; }
for T in ph__pm30d log10_cond25_us_cm__pm30d log10_chloride_mg_l__pm30d log10_no3n_mg_l__pm30d \
         log10_nh4n_mg_l__pm30d log10_po4p_mg_l__pm30d; do
  [ -f "$(dirname "$LOG")/$T/in.npz" ] || step prepare --target "$T"
  for U in final k0 k1 k2 k3 k4; do
    step unit --impl authors --target "$T" --unit "$U"
    step unit --impl ours --target "$T" --unit "$U"
  done
  step combine --target "$T"
done
step report --log
echo "$(date -Is) probe complete" >> "$LOG"
