#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# M5 round-3 CPU queue under addendum_11: the ONE M5 CPU-only queue worker (the launcher is pinned, review F13). It
# takes over from `bioassess_r3_cpu_queue_10.sh`. Lead CPU rules of 2026-12-08: 4 threads per python process, `nice -n 10`,
# at most 2 M5 CPU-only jobs while the host load is above 60 (3 below 60). Every job runs under `timeout -k 120`.
#
# Steps, in order, each under the code-pin entry named by $1 (`ftrack.assert_codepin` refuses on any changed file):
#   0. wait until no step of the earlier queue is still running (probe unit, inputs, or one of its loops), so no unit
#      runs twice;
#   1. the French inputs: station tables out of the locked store with no chemistry, then the inputs design (F-Z only);
#   2. the MEMLMc cost probe, resumed: `prepare` only if its inputs are missing; a unit whose output exists for the same
#      inputs skips itself (R7); then `combine` and `report`;
#   3. the UK reproduction remainder and the kNN-MAT re-run (q1), then `b2_lgbm_zs` (w1): the UK reference set (G5);
#   4. the F-Z references on French development rows (UK-trained, unscored until G4): untuned, with the assemblage
#      variants and the multi-output RF (fz1), then tuned (fz2), then bio.infer (fzb);
#   5. the remaining UK tuned GBMs (q2). `lgbm_full_tuned__nocoords` and `_2a__nocoords` run in worker x2.
# Usage (detached by the caller with setsid nohup): bioassess_r3_cpu_queue_10.sh <codepin_sha256>
set -u
SHA="$1"
REPO=/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM
PY=/home/bcheng/miniconda3/envs/sentinel2/bin/python
LOOP="$REPO/scripts/eval/bioassess_r3_ukdev_loop.sh"
FLOOP="$REPO/scripts/eval/bioassess_r3_fdev_loop.sh"
M="$REPO/scripts/eval/bioassess_r3_memlmc_probe.py"
RUNS="${SENTINEL_RUNS:-/home/bcheng/STOCKHOLM/sentinel_runs}"
L="$RUNS/bioassess/round3/memlmc_probe/loop.log"
FL="$RUNS/bioassess/round3/fdev_r3/loop.log"
PROBE="$RUNS/bioassess/round3/memlmc_probe/ph__pm30d"
DESIGN="$RUNS/bioassess/f_track/fdev_r3/design_inputs.pkl"
mkdir -p "$RUNS/bioassess/round3/memlmc_probe" "$RUNS/bioassess/round3/fdev_r3"
cd "$REPO" || exit 1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""

echo "$(date -Is) queue_11 start pid $$ codepin ${SHA:0:12}; waiting for the earlier queue's running step" >> "$FL"
while pgrep -f "[b]ioassess_r3_memlmc_probe.py unit|[b]ioassess_f_extract_inputs.py|[b]ioassess_f_fdev.py design|[b]ioassess_r3_ukdev_loop.sh (q1|w1|q2) |[b]ioassess_r3_fdev_loop.sh (fz1|fz2|fzb) " > /dev/null; do
  sleep 60
done

if [ ! -f "$DESIGN" ]; then
  echo "$(date -Is) inputs: extract (no chemistry) and design" >> "$FL"
  timeout -k 120 6900 nice -n 10 "$PY" -B "$REPO/scripts/data/bioassess_f_extract_inputs.py" --codepin-sha "$SHA" \
    >> "$RUNS/bioassess/round3/fdev_r3/inputs.log" 2>&1 \
    && timeout -k 120 6900 nice -n 10 "$PY" -B "$REPO/scripts/eval/bioassess_f_fdev.py" design --form inputs \
       --codepin-sha "$SHA" >> "$RUNS/bioassess/round3/fdev_r3/inputs.log" 2>&1
  echo "$(date -Is) inputs exit $?" >> "$FL"
fi

echo "$(date -Is) memlmc probe resume (codepin ${SHA:0:12})" >> "$L"
ok=1
steps=("unit --unit glove" "unit --unit final" "unit --unit k0" "unit --unit k1" "unit --unit k2" "unit --unit k3"
       "unit --unit k4")
[ -f "$PROBE/in.npz" ] && [ -f "$PROBE/meta.json" ] || steps=("prepare" "${steps[@]}")
for step in "${steps[@]}"; do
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
bash "$FLOOP" fz1 "$SHA" F-Z pool_mean,month_clim,rf_geography,nearest_station,wapls2,knn_mat,wapls2_dia,wapls2_2a,knn_mat_dia,knn_mat_2a,idx_ols,idx_ols_geo,idx_rf,idx_rf_geo,rf__community,rf__coords,rf__nocoords,gbm__community,gbm__coords,gbm__nocoords,b2_rf_zs,mo_rf__community,mo_rf__coords,mo_rf__nocoords 60
bash "$FLOOP" fz2 "$SHA" F-Z lgbm_full_tuned__nocoords,lgbm_full_tuned_2a__nocoords,b2_lgbm_zs,lgbm_full_tuned__coords,lgbm_full_tuned_2a__coords,lgbm_full_tuned__community 60
bash "$FLOOP" fzb "$SHA" F-Z bioinfer 60
bash "$LOOP" q2 "$SHA" lgbm_full_tuned__coords,lgbm_full_tuned_2a__coords,lgbm_full_tuned__community 60
echo "$(date -Is) queue_11 end" >> "$FL"
