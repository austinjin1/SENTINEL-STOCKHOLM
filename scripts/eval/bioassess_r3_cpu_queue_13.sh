#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# M5 round-3 CPU queue under addendum_13 (pinned launcher, review F13). It takes over from `bioassess_r3_cpu_queue_11.sh`.
# Lead rulings of 2026-12-08: the chemistry pull no longer counts as an M5 CPU job, so M5 runs up to three CPU-only
# workers while the host load is below 60 (two above): this queue's two lanes and the UK worker x2. Every python process
# has 4 threads and runs under `nice -n 10` and `timeout -k 120`.
#   0. both lanes wait until the earlier queue's running step has ended (a probe unit, the inputs, or one of its loops);
#   A. the inputs design again (it now carries the NRSA development rows of the F-Z pool option), the MEMLMc cost probe
#      resumed (finished units skip themselves, R7) with `combine` and `report`, the UK reproduction remainder (q1).
#      The UK tuned GBMs on `coords` and [community] (the old q2) are not in the UK reference set (2026-11-11T00:00Z
#      line) and are dropped;
#   B. `b2_lgbm_zs` on the UK design (w1), then the F-Z references on French development rows (UK-trained, unscored
#      until G4): the untuned bases with their single changes except "+rd" (fz1), the tuned GBM bases (fz2), bio.infer
#      (fzb). "+rd", the combinations and the tuned GBMs' proxy variants follow G4 (`bioassess_r3_postg4_13.sh`).
# Usage (detached by the caller with setsid nohup): bioassess_r3_cpu_queue_13.sh <codepin_sha256>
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
DESIGN_JSON="$RUNS/bioassess/f_track/fdev_r3/design_inputs.json"
mkdir -p "$RUNS/bioassess/round3/memlmc_probe" "$RUNS/bioassess/round3/fdev_r3"
cd "$REPO" || exit 1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""

echo "$(date -Is) queue_13 start pid $$ codepin ${SHA:0:12}; waiting for the earlier queue's running step" >> "$FL"
while pgrep -f "[b]ioassess_r3_memlmc_probe.py unit|[b]ioassess_f_extract_inputs.py|[b]ioassess_f_fdev.py design|[b]ioassess_r3_ukdev_loop.sh (q1|w1|q2) |[b]ioassess_r3_fdev_loop.sh (fz1|fz2|fzb) " > /dev/null; do
  sleep 60
done

lane_a() {
  if ! grep -q '"n_nrsa_rows"' "$DESIGN_JSON" 2>/dev/null; then
    echo "$(date -Is) queue_13 A: inputs design with the NRSA rows" >> "$FL"
    timeout -k 120 6900 nice -n 10 "$PY" -B "$REPO/scripts/eval/bioassess_f_fdev.py" design --form inputs \
      --codepin-sha "$SHA" >> "$RUNS/bioassess/round3/fdev_r3/inputs.log" 2>&1
    echo "$(date -Is) queue_13 A: inputs exit $?" >> "$FL"
  fi
  echo "$(date -Is) memlmc probe resume (codepin ${SHA:0:12})" >> "$L"
  local ok=1 step
  for step in "unit --unit glove" "unit --unit final" "unit --unit k0" "unit --unit k1" "unit --unit k2" \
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
  echo "$(date -Is) queue_13 lane A end" >> "$FL"
}

lane_b() {
  sleep 300                                    # let lane A rebuild the inputs design first
  while pgrep -f "[b]ioassess_f_fdev.py design" > /dev/null; do sleep 60; done
  bash "$LOOP" w1 "$SHA" b2_lgbm_zs 60
  local B="" v
  for v in rf__community rf__coords rf__nocoords gbm__community gbm__coords gbm__nocoords mo_rf__community \
           mo_rf__coords mo_rf__nocoords; do
    B="$B,$v"
    for f in +dia +dionly +prev +aux @nrsa; do
      case "$v$f" in mo_rf__*+aux) ;; *) B="$B,$v$f" ;; esac
    done
  done
  bash "$FLOOP" fz1 "$SHA" F-Z "pool_mean,month_clim,rf_geography,nearest_station,wapls2,knn_mat,wapls2_dia,wapls2_2a,knn_mat_dia,knn_mat_2a,idx_ols,idx_ols_geo,idx_rf,idx_rf_geo,b2_rf_zs$B" 60
  bash "$FLOOP" fz2 "$SHA" F-Z lgbm_full_tuned__nocoords,lgbm_full_tuned_2a__nocoords,b2_lgbm_zs,lgbm_full_tuned__coords,lgbm_full_tuned_2a__coords,lgbm_full_tuned__community 60
  bash "$FLOOP" fzb "$SHA" F-Z bioinfer 60
  echo "$(date -Is) queue_13 lane B end" >> "$FL"
}

lane_a &
lane_b &
wait
echo "$(date -Is) queue_13 end" >> "$FL"
