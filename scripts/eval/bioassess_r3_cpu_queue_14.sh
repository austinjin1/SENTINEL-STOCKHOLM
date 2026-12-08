#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# M5 round-3 queue under addendum_14 (pinned launcher). It takes over from `bioassess_r3_cpu_queue_13.sh`, whose lane B
# was stopped before its F-Z French references so that addendum_14 (TabPFN rev1, the final MEMLM / MEMLMc ruling, the
# G4 anchors, the ma_zs_flat entry) is registered before any French fit.
# CPU (lead rules of 2026-12-08): at most three M5 CPU-only workers while the host load is below 60 (two above; the
# chemistry pull is exempt and has ended), checked before each loop starts. Every python process has 4 threads and
# runs under `nice -n 10`.
#   F. the F-Z references on French development rows (UK-trained, unscored until G4): the untuned bases with their
#      single changes except "+rd" (fz1), the tuned GBM bases (fz2), bio.infer (fzb). It no longer waits for w1.
#   W. `b2_lgbm_zs` on the UK design (w1), resumed once the addendum_13 pass still running has ended.
#   X. the UK tuned GBMs (x2), resumed once the addendum_13 pass still running has ended: one unit per pass, killed
#      after 175 minutes (lead ruling M-4, row 16cb265461d0: up to 3 h for this worker's CPU processes).
# GPU (lead instruction of 2026-12-08: GPUs 6 and 7 are free; M6's Pc-Q re-run has priority on GPUs 6-9):
#   G. the optional ablation `ma_zs_flat` of #7 on the UK design (amendment §5; dated entry of addendum_14): a timing
#      run of 2 epochs that fixes the chunk length (§9.1), then two workers through `bioassess_r3_ma_ablation_loop.sh`,
#      which yields to a waiting Pc-Q process at every segment boundary. B2: nothing is scored or printed.
# Usage (detached by the caller with setsid nohup): bioassess_r3_cpu_queue_14.sh <codepin_sha256>
set -u
SHA="$1"
REPO=/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM
PY=/home/bcheng/miniconda3/envs/sentinel2/bin/python
LOOP="$REPO/scripts/eval/bioassess_r3_ukdev_loop.sh"
FLOOP="$REPO/scripts/eval/bioassess_r3_fdev_loop.sh"
ALOOP="$REPO/scripts/eval/bioassess_r3_ma_ablation_loop.sh"
RUNS="${SENTINEL_RUNS:-/home/bcheng/STOCKHOLM/sentinel_runs}"
FL="$RUNS/bioassess/round3/fdev_r3/loop.log"
UL="$RUNS/bioassess/round3/ukdev_r3"
mkdir -p "$RUNS/bioassess/round3/fdev_r3" "$UL"
cd "$REPO" || exit 1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
echo "$(date -Is) queue_14 start pid $$ codepin ${SHA:0:12}" >> "$FL"
slot_ok() {      # lead CPU rule: at most 3 M5 CPU-only workers while the 1-min load is below 60, at most 2 above
  local load n
  load=$(cut -d' ' -f1 /proc/loadavg)
  n=$(pgrep -fc '^bash [^ ]*bioassess_r3_(ukdev|fdev)_loop\.sh ')
  awk -v l="$load" -v n="$n" 'BEGIN { exit !((l < 60 && n < 3) || (l >= 60 && n < 2)) }'
}
wait_slot() { while ! slot_ok; do sleep 120; done; }

lane_f() {
  local B="" v f
  for v in rf__community rf__coords rf__nocoords gbm__community gbm__coords gbm__nocoords mo_rf__community \
           mo_rf__coords mo_rf__nocoords; do
    B="$B,$v"
    for f in +dia +dionly +prev +aux @nrsa; do
      case "$v$f" in mo_rf__*+aux) ;; *) B="$B,$v$f" ;; esac
    done
  done
  wait_slot
  CUDA_VISIBLE_DEVICES="" bash "$FLOOP" fz1 "$SHA" F-Z "pool_mean,month_clim,rf_geography,nearest_station,wapls2,knn_mat,wapls2_dia,wapls2_2a,knn_mat_dia,knn_mat_2a,idx_ols,idx_ols_geo,idx_rf,idx_rf_geo,b2_rf_zs$B" 60
  wait_slot
  CUDA_VISIBLE_DEVICES="" bash "$FLOOP" fz2 "$SHA" F-Z lgbm_full_tuned__nocoords,lgbm_full_tuned_2a__nocoords,b2_lgbm_zs,lgbm_full_tuned__coords,lgbm_full_tuned_2a__coords,lgbm_full_tuned__community 60
  wait_slot
  CUDA_VISIBLE_DEVICES="" bash "$FLOOP" fzb "$SHA" F-Z bioinfer 60
  echo "$(date -Is) queue_14 lane F end" >> "$FL"
}

lane_w() {
  while pgrep -f "[b]ioassess_f_ukdev.py refs --models b2_lgbm_zs " > /dev/null; do sleep 60; done
  sleep 30; wait_slot
  CUDA_VISIBLE_DEVICES="" bash "$LOOP" w1 "$SHA" b2_lgbm_zs 60
  echo "$(date -Is) queue_14 lane W end" >> "$FL"
}

lane_x() {
  while pgrep -f "[b]ioassess_f_ukdev.py refs --models lgbm_full_tuned__nocoords,lgbm_full_tuned_2a__nocoords " \
        > /dev/null; do sleep 60; done
  sleep 60; wait_slot
  CUDA_VISIBLE_DEVICES="" KILL_MIN=175 bash "$LOOP" x2 "$SHA" lgbm_full_tuned__nocoords,lgbm_full_tuned_2a__nocoords 1
  echo "$(date -Is) queue_14 lane X end" >> "$FL"
}

lane_g() {
  local A="ANGLIAN - CENTRAL,ANGLIAN - NORTHERN,MIDLANDS - EAST,NORTH EAST - NORTH EAST,NORTH WEST - NORTH,SOUTH WEST - CORNWALL,SOUTH WEST - NORTH WESSEX,SOUTHERN - KENT & E. SUSSEX,THAMES - NORTH EAST,THAMES - WEST"
  local B="ANGLIAN - EASTERN,MIDLANDS - CENTRAL,MIDLANDS - WEST,NORTH EAST - YORKSHIRE,NORTH WEST - SOUTH,SOUTH WEST - DEVON,SOUTH WEST - SOUTH WESSEX,SOUTHERN - SOLENT & S. DOWNS,THAMES - SOUTH EAST"
  local T="$UL/timing_ma_zs_flat.log" ep chunk
  echo "$(date -Is) queue_14 G: ma_zs_flat timing run (2 epochs)" >> "$FL"
  SENTINEL_GPUS="${SENTINEL_GPUS:-6,7,8,9}" timeout -k 120 3600 "$PY" -B -m sentinel.core.gpu --name m5_timing_ma_zs_flat \
    --min-free-mb 9000 -- "$PY" -B "$REPO/scripts/eval/bioassess_f_ukdev.py" ma --recipe ma_zs_flat --time-only 2 \
    --areas "ANGLIAN - CENTRAL" --threads 4 --codepin-sha "$SHA" >> "$T" 2>&1 \
    || { echo "$(date -Is) queue_14 G: timing run FAILED; report to the lead" >> "$FL"; return 1; }
  ep=$(sed -n 's/.*: 2 epochs, \([0-9.]*\) s\/epoch.*/\1/p' "$T" | tail -n 1)
  [ -n "$ep" ] || { echo "$(date -Is) queue_14 G: no epoch time in $T; report to the lead" >> "$FL"; return 1; }
  chunk=$("$PY" -c "import sys; print(int(min(100, max(1, 5400 // float(sys.argv[1])))))" "$ep")   # §9.1 rule
  echo "$(date -Is) queue_14 G: ma_zs_flat $ep s/epoch, chunk_epochs $chunk" >> "$FL"
  bash "$ALOOP" g_flat_a "$SHA" ma_zs_flat "$A" "$chunk" &
  sleep 90
  bash "$ALOOP" g_flat_b "$SHA" ma_zs_flat "$B" "$chunk" &
  wait
  echo "$(date -Is) queue_14 lane G end" >> "$FL"
}

lane_g &
lane_f &
lane_w &
lane_x &
wait
echo "$(date -Is) queue_14 end" >> "$FL"
