#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# M5 round-3 work after the lead's G4 row, under addendum_16 (pinned launcher). It replaces `bioassess_r3_postg4_14.sh`,
# whose run of 2026-12-08 stopped at the labelled design (`fdesign.build_dev` required the UK-only targets in the
# French labels; fixed in addendum_16). Its chemistry step had finished, so it is skipped when the full extraction's
# record exists. The extractor itself refuses without the G4 row.
# CPU: each CPU step starts only while fewer than three M5 CPU workers run (lead rule; 4 threads, `nice -n 10`,
# `timeout -k 120`). GPU: three lanes through the lock helper on the cards of `SENTINEL_GPUS`, which the caller sets to
# the cards the lead frees at G4 (M6's Pc-Q re-run has priority on GPUs 6-9 until it has finished; lead, 2026-12-08).
#   1. the unlocked chemistry, the labelled design, the §9.1 chunk plan;
#   2. GPU lanes: A #7 French predictions then #2; B #10 then #3; C #1, #4', #9;
#   3. MEMLM is not run here: `bioassess_r3_memlm_lanes_16.sh` runs it in two lanes (lead ruling of 2026-12-08), the
#      first from the end of the prep below, the second once w1 is done;
#   4. per track (F-A, F-T): every reference, and every item-6 base with its single changes (variant protocol);
#      F-Z: the "+rd" single changes (they need the units) and any final target the pre-G4 run did not cover;
#   5. per track: `table`, the combinations (`variant-plan --phase combos`, then their runs), `table`, the tuned GBMs'
#      proxy variants (`--phase tuned`, then their runs), `table`, `region-offset`, `table`.
#   6. when the references are done, the UK worker x2 resumes (lead: after the references, not ahead of them; M-4:
#      one unit per pass, killed after 175 minutes).
# `decide` and the candidate tables are run by hand after G5.
# Usage (detached by the caller with setsid nohup): SENTINEL_GPUS=<cards> bioassess_r3_postg4_16.sh <codepin_sha256>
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
OUTD="$RUNS/bioassess/f_track/fdev_r3"
mkdir -p "$RUNS/bioassess/round3/fdev_r3"
cd "$REPO" || exit 1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4

: "${SENTINEL_GPUS:?set SENTINEL_GPUS to the cards the lead frees at G4}"
export SENTINEL_GPUS
SLOT_LOCK="$RUNS/bioassess/round3/fdev_r3/.cpu_slot.lock"
n_cpu() {      # M5 CPU-only workers: the UK / French loops and the python steps of this launcher (GPU loops excluded)
  local a b
  a=$(pgrep -fc '^bash [^ ]*bioassess_r3_(ukdev|fdev)_loop\.sh ')
  b=$(pgrep -fc "^$PY -B [^ ]*(bioassess_f_memlm_fdev\.py (run|choose-form)|bioassess_f_extract_chemistry\.py|bioassess_f_chunk_plan\.py|bioassess_f_fdev\.py (design|table|variant-plan|region-offset))")
  echo $(( a + b ))
}
wait_slot() {  # one waiter at a time; the lock is held 30 s after a slot is found, so the new worker is counted
  exec 9>"$SLOT_LOCK"
  flock 9
  while :; do         # at most 3 M5 CPU-only workers while the 1-min load is below 60, at most 2 above (lead rule)
    awk -v l="$(cut -d' ' -f1 /proc/loadavg)" -v n="$(n_cpu)" 'BEGIN { exit !((l < 60 && n < 3) || (l >= 60 && n < 2)) }' && break
    sleep 60
  done
  ( sleep 30; flock -u 9 ) &
  exec 9>&-
}
echo "$(date -Is) postg4_16 start pid $$ codepin ${SHA:0:12} gpus $SENTINEL_GPUS; waiting for a CPU slot" >> "$FL"
step() { echo "$(date -Is) postg4_16 $1" >> "$FL"; shift; wait_slot; CUDA_VISIBLE_DEVICES="" timeout -k 120 6900 \
         nice -n 10 "$@" >> "$LOG" 2>&1 || { echo "$(date -Is) postg4_16 FAILED: $*" >> "$FL"; exit 1; }; }
UNLOCKED=$("$PY" -B -c "from sentinel.models.bioassess import ftrack as F; print(F.unlocked_dir())")
if "$PY" -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get('chemistry') == 'full' else 1)" \
     "$UNLOCKED/EXTRACT_full.json" 2> /dev/null; then
  echo "$(date -Is) postg4_16 chemistry: the full extraction after G4 is recorded ($UNLOCKED/EXTRACT_full.json); skipped" >> "$FL"
else
  step "chemistry" "$PY" -B "$REPO/scripts/data/bioassess_f_extract_chemistry.py" --codepin-sha "$SHA"
fi
step "labelled design" "$PY" -B "$S" design --form labelled --codepin-sha "$SHA"
step "chunk plan" "$PY" -B "$REPO/scripts/eval/bioassess_f_chunk_plan.py" --codepin-sha "$SHA"
CP="$OUTD/chunk_plan.json"
ch() { "$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['plan'][sys.argv[2]]['chunk_epochs'])" "$CP" "$1"; }
C2=$(ch ma_full); C3=$(ch ma_full_rc); C1=$(ch ma_inv); C4=$(ch ma_full_noattn); C9=$(ch ma_full_st)
echo "$(date -Is) postg4_16 chunk epochs: #1 $C1 #2 $C2 #3 $C3 #4' $C4 #9 $C9" >> "$FL"

lane() { for job in "$@"; do eval "bash $FMA $job"; done; }
setsid nohup bash -c "$(declare -f lane); FMA=$FMA; lane 'p7 $SHA F-Z ma_zs \"\" 100' 'a2 $SHA F-A ma_full \"\" $C2'" \
  > /dev/null 2>&1 < /dev/null &
sleep 60
setsid nohup bash -c "$(declare -f lane); FMA=$FMA; lane 'p10 $SHA F-Z ma_zs_inv \"\" 100' 'a3 $SHA F-A ma_full_rc \"\" $C3'" \
  > /dev/null 2>&1 < /dev/null &
sleep 60
setsid nohup bash -c "$(declare -f lane); FMA=$FMA; lane 'a1 $SHA F-A ma_inv \"\" $C1' 'a4 $SHA F-A ma_full_noattn \"\" $C4' 'a9 $SHA F-A ma_full_st \"\" $C9'" \
  > /dev/null 2>&1 < /dev/null &

variants() {   # base names with the single changes of the track ($1: pool change)
  local out="" v f
  for v in "${@:2}"; do
    out="$out,$v"
    for f in +dia +dionly +prev +rd +aux "$1"; do
      case "$v$f" in mo_rf__*+aux) ;; *) out="$out,$v$f" ;; esac
    done
  done
  echo "${out#,}"
}
REFS_FA=pool_mean,month_clim,rf_geography,nearest_station,wapls2,knn_mat,wapls2_dia,wapls2_2a,knn_mat_dia,knn_mat_2a,idx_delivered_ols,idx_delivered_ols_geo,idx_delivered_rf,idx_delivered_rf_geo,f_rf_member,f_lgbm_member,lgbm_full_tuned_2a__cctx,lgbm_full_tuned__community,lgbm_full_tuned__cctx
for T in F-A F-T; do
  wait_slot
  CUDA_VISIBLE_DEVICES="" bash "$FLOOP" "c1_$T" "$SHA" "$T" "$REFS_FA,$(variants @fr rf__community rf__cctx gbm__community gbm__cctx mo_rf__community mo_rf__cctx)" 60
  wait_slot
  CUDA_VISIBLE_DEVICES="" bash "$FLOOP" "cb_$T" "$SHA" "$T" bioinfer 60
done
wait_slot
RD_FZ=$(for v in rf__community rf__coords rf__nocoords gbm__community gbm__coords gbm__nocoords mo_rf__community mo_rf__coords mo_rf__nocoords; do printf ',%s+rd' "$v"; done)
CUDA_VISIBLE_DEVICES="" bash "$FLOOP" "cz" "$SHA" F-Z "pool_mean,month_clim,rf_geography,nearest_station,wapls2,knn_mat,wapls2_dia,wapls2_2a,knn_mat_dia,knn_mat_2a,idx_ols,idx_ols_geo,idx_rf,idx_rf_geo,b2_rf_zs,b2_lgbm_zs,lgbm_full_tuned__community,lgbm_full_tuned__coords,lgbm_full_tuned__nocoords,lgbm_full_tuned_2a__coords,lgbm_full_tuned_2a__nocoords,bioinfer$(variants @nrsa rf__community rf__coords rf__nocoords gbm__community gbm__coords gbm__nocoords mo_rf__community mo_rf__coords mo_rf__nocoords | sed 's/^/,/')$RD_FZ" 60

planrun() {   # $1 track, $2 phase: table, plan, then the planned runs
  step "table $1" "$PY" -B "$S" table --track "$1" --codepin-sha "$SHA"
  step "variant plan $1 $2" "$PY" -B "$S" variant-plan --track "$1" --phase "$2" --codepin-sha "$SHA"
  "$PY" -c "import json,sys; p=json.load(open(sys.argv[1])); [print(m + ' ' + ','.join(t)) for m, t in p['runs'].items()]" \
    "$OUTD/variant_plan_$1.json" | while read -r m ts; do
      wait_slot
      CUDA_VISIBLE_DEVICES="" bash "$FLOOP" "plan_$1" "$SHA" "$1" "$m" 60 "$ts"
    done
}
for T in F-A F-T F-Z; do
  planrun "$T" combos
  planrun "$T" tuned
  step "table $T" "$PY" -B "$S" table --track "$T" --codepin-sha "$SHA"
  for i in $(seq 1 40); do                       # resumable per pool: passes of at most 100 minutes
    echo "$(date -Is) postg4_16 region-offset $T pass $i" >> "$FL"
    wait_slot
    CUDA_VISIBLE_DEVICES="" timeout -k 120 6900 nice -n 10 "$PY" -B "$S" region-offset --track "$T" --max-minutes 100 \
      --threads 4 --codepin-sha "$SHA" >> "$LOG" 2>&1
    rc=$?
    [ "$rc" -eq 0 ] && break
    [ "$rc" -ne 3 ] && { echo "$(date -Is) postg4_16 FAILED: region-offset $T exit $rc" >> "$FL"; exit 1; }
  done
  step "table $T (final)" "$PY" -B "$S" table --track "$T" --codepin-sha "$SHA"
done
echo "$(date -Is) postg4_16 CPU part done (the references); x2 resumes" >> "$FL"
wait_slot
CUDA_VISIBLE_DEVICES="" KILL_MIN=175 bash "$REPO/scripts/eval/bioassess_r3_ukdev_loop.sh" x2 "$SHA" \
  lgbm_full_tuned__nocoords,lgbm_full_tuned_2a__nocoords 1
echo "$(date -Is) postg4_16 x2 loop ended; decide and the candidate tables are next (G5)" >> "$FL"
