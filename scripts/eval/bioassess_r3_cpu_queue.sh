#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# M5 round-3 CPU queue: the ONE M5 CPU-only worker (review of addendum_01, F13: the launcher is pinned). Under the
# lead's CPU rules of 2026-12-08, M5 runs at most 2 CPU-only jobs while the host load is above 60: the step-C pull
# and this queue. Every python process here has 4 threads and runs under `nice -n 10`.
#
# Steps, in order. Each runs under the code-pin entry named by $1 (`ftrack.assert_codepin` refuses on any changed
# pinned file):
#   1. the MEMLMc cost probe, pH on one UK fold. Lead ruling 2026-12-07: measure MEMLMc and report its cost before any
#      candidate number;
#   2. the UK reproduction remainder and the kNN-MAT re-run (review F12);
#   3. `b2_lgbm_zs`, the B1 member of #8;
#   4. the tuned GBMs on the UK design: `nocoords`, then `_2a` with its pool-prevalence columns (F1), then `coords`
#      and [community].
# Usage (detached by the caller with setsid nohup): bioassess_r3_cpu_queue.sh <codepin_sha256>
set -u
SHA="$1"
REPO=/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM
PY=/home/bcheng/miniconda3/envs/sentinel2/bin/python
LOOP="$REPO/scripts/eval/bioassess_r3_ukdev_loop.sh"
M="$REPO/scripts/eval/bioassess_r3_memlmc_probe.py"
RUNS="${SENTINEL_RUNS:-/home/bcheng/STOCKHOLM/sentinel_runs}/bioassess/round3"
L="$RUNS/memlmc_probe/loop.log"
mkdir -p "$RUNS/memlmc_probe"
cd "$REPO" || exit 1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""

echo "$(date -Is) memlmc probe start (codepin ${SHA:0:12})" >> "$L"
ok=1
for step in "prepare" "unit --unit glove" "unit --unit final" "unit --unit k0" "unit --unit k1" "unit --unit k2" \
            "unit --unit k3" "unit --unit k4"; do
  echo "$(date -Is) $step" >> "$L"
  # shellcheck disable=SC2086
  timeout -k 120 6900 nice -n 10 "$PY" -B "$M" $step --target ph__pm30d --codepin-sha "$SHA" >> "$L" 2>&1 \
    || { echo "$(date -Is) FAILED: $step" >> "$L"; ok=0; break; }
done
if [ "$ok" -eq 1 ]; then
  nice -n 10 "$PY" -B "$M" combine --target ph__pm30d >> "$L" 2>&1 \
    && nice -n 10 "$PY" -B "$M" report --log --codepin-sha "$SHA" >> "$L" 2>&1
  echo "$(date -Is) memlmc probe complete" >> "$L"
fi
bash "$LOOP" q1 "$SHA" knn_mat,rf__nocoords,gbm__nocoords,b2_rf_zs 60
bash "$LOOP" w1 "$SHA" b2_lgbm_zs 60
bash "$LOOP" q2 "$SHA" lgbm_full_tuned__nocoords,lgbm_full_tuned_2a__nocoords,lgbm_full_tuned__coords,lgbm_full_tuned_2a__coords,lgbm_full_tuned__community 60
