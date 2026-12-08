#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# M5 round-3 work after the lead's G4 row (addendum_12; the launcher is pinned, review F13). Its first step refuses
# without the G4 row (`extract_locked(chemistry="full")` asserts it). One M5 CPU-only worker (it takes the slot the
# chemistry pull frees at G3) plus three GPU lanes (GPUs 1, 3, 4). Every job runs under the code-pin entry $1, with
# 4 threads per python process, `nice -n 10` for CPU jobs, and `timeout -k 120` around each pass.
#   CPU:  1. the unlocked chemistry (rows <= 2021), the labelled design, the §9.1 chunk plan;
#         2. the F-A references, then F-T, cheap families first, then the tuned GBMs and bio.infer (MEMLM / MEMLMc wait
#            for the lead's cost decision; `bioassess_f_memlm_fdev.py`);
#         3. F-Z references again: done columns skip, so only a final target that the pre-G4 run did not cover is fitted.
#   GPU:  A. #7 French predictions (fit stored before G4), then #2 on every unit;
#         B. #10 French predictions, then #3;
#         C. #1, then #4', then #9.
# Usage (detached by the caller with setsid nohup): bioassess_r3_postg4.sh <codepin_sha256>
set -u
SHA="$1"
REPO=/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM
PY=/home/bcheng/miniconda3/envs/sentinel2/bin/python
S="$REPO/scripts/eval/bioassess_f_fdev.py"
FLOOP="$REPO/scripts/eval/bioassess_r3_fdev_loop.sh"
FMA="$REPO/scripts/eval/bioassess_r3_fma_loop.sh"
RUNS="${SENTINEL_RUNS:-/home/bcheng/STOCKHOLM/sentinel_runs}"
FL="$RUNS/bioassess/round3/fdev_r3/loop.log"
LOG="$RUNS/bioassess/round3/fdev_r3/postg4.log"
mkdir -p "$RUNS/bioassess/round3/fdev_r3"
cd "$REPO" || exit 1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4

echo "$(date -Is) postg4 start pid $$ codepin ${SHA:0:12}" >> "$FL"
step() { echo "$(date -Is) postg4 $1" >> "$FL"; shift; CUDA_VISIBLE_DEVICES="" timeout -k 120 6900 nice -n 10 "$@" >> "$LOG" 2>&1 \
         || { echo "$(date -Is) postg4 FAILED: $*" >> "$FL"; exit 1; }; }
step "chemistry" "$PY" -B "$REPO/scripts/data/bioassess_f_extract_chemistry.py" --codepin-sha "$SHA"
step "labelled design" "$PY" -B "$S" design --form labelled --codepin-sha "$SHA"
step "chunk plan" "$PY" -B "$REPO/scripts/eval/bioassess_f_chunk_plan.py" --codepin-sha "$SHA"
CP="$RUNS/bioassess/f_track/fdev_r3/chunk_plan.json"
ch() { "$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['plan'][sys.argv[2]]['chunk_epochs'])" "$CP" "$1"; }
C2=$(ch ma_full); C3=$(ch ma_full_rc); C1=$(ch ma_inv); C4=$(ch ma_full_noattn); C9=$(ch ma_full_st)
echo "$(date -Is) postg4 chunk epochs: #1 $C1 #2 $C2 #3 $C3 #4' $C4 #9 $C9" >> "$FL"

lane() { for job in "$@"; do eval "bash $FMA $job"; done; }
setsid nohup bash -c "$(declare -f lane); FMA=$FMA; lane 'p7 $SHA F-Z ma_zs \"\" 100' 'a2 $SHA F-A ma_full \"\" $C2'" \
  > /dev/null 2>&1 < /dev/null &
sleep 60
setsid nohup bash -c "$(declare -f lane); FMA=$FMA; lane 'p10 $SHA F-Z ma_zs_inv \"\" 100' 'a3 $SHA F-A ma_full_rc \"\" $C3'" \
  > /dev/null 2>&1 < /dev/null &
sleep 60
setsid nohup bash -c "$(declare -f lane); FMA=$FMA; lane 'a1 $SHA F-A ma_inv \"\" $C1' 'a4 $SHA F-A ma_full_noattn \"\" $C4' 'a9 $SHA F-A ma_full_st \"\" $C9'" \
  > /dev/null 2>&1 < /dev/null &

CHEAP=pool_mean,month_clim,rf_geography,nearest_station,wapls2,knn_mat,wapls2_dia,wapls2_2a,knn_mat_dia,knn_mat_2a,idx_delivered_ols,idx_delivered_ols_geo,idx_delivered_rf,idx_delivered_rf_geo,rf__community,rf__cctx,gbm__community,gbm__cctx,f_rf_member,mo_rf__community,mo_rf__cctx
TUNED=lgbm_full_tuned__cctx,lgbm_full_tuned_2a__cctx,f_lgbm_member,lgbm_full_tuned__community
for T in F-A F-T; do
  bash "$FLOOP" "c1_$T" "$SHA" "$T" "$CHEAP" 60
done
for T in F-A F-T; do
  bash "$FLOOP" "c2_$T" "$SHA" "$T" "$TUNED" 60
  bash "$FLOOP" "cb_$T" "$SHA" "$T" bioinfer 60
done
bash "$FLOOP" "cz" "$SHA" F-Z pool_mean,month_clim,rf_geography,nearest_station,wapls2,knn_mat,wapls2_dia,wapls2_2a,knn_mat_dia,knn_mat_2a,idx_ols,idx_ols_geo,idx_rf,idx_rf_geo,rf__community,rf__coords,rf__nocoords,gbm__community,gbm__coords,gbm__nocoords,b2_rf_zs,mo_rf__community,mo_rf__coords,mo_rf__nocoords,lgbm_full_tuned__nocoords,lgbm_full_tuned_2a__nocoords,b2_lgbm_zs,lgbm_full_tuned__coords,lgbm_full_tuned_2a__coords,lgbm_full_tuned__community,bioinfer 60
echo "$(date -Is) postg4 CPU part done; the region-offset, table and decide stages follow by hand" >> "$FL"
