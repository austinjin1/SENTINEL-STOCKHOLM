#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# M5 round-3 work after the lead's G4 re-stamp, under addendum_18 (pinned launcher): the resume of
# `bioassess_r3_postg4_17.sh` after the switchover to addendum_18 (stage B). The 17 launcher and its loops were stopped
# between passes; each pass running then finished under addendum_17b. This launcher runs the same work: a step whose
# output exists is skipped (the chemistry, the labelled design and the chunk plan, all built under addendum_17b; this
# entry changes none of their code), a GPU job starts only when its addendum_17b pass has ended, and the CPU part
# starts when the addendum_17b refs pass has ended. Fits and stored predictions resume. Every French fit refuses a
# design not built from the codes file in force (addendum_17). The CPU part stops after the references: the variant
# plans, the combinations, the tuned phase, the region-offset models and the tables come after the reviewer's re-check
# of addendum_18. A worker that exits non-zero stops this launcher (review B5).
# CPU: each CPU step starts only while fewer than three M5 CPU workers run (lead rule; 4 threads, `nice -n 10`,
# `timeout -k 120`). GPU: three lanes through the lock helper on the cards of `SENTINEL_GPUS`, which the caller sets to
# the cards the lead frees at G4 (M6's Pc-Q re-run has priority on GPUs 6-9 until it has finished; lead, 2026-12-08).
#   1. the unlocked chemistry, the labelled design, the §9.1 chunk plan;
#   2. GPU lanes: A #7 French predictions then #2; B #10 then #3; C #1, #4', #9 (#7's and #10's French predictions
#      are skipped when stored for this labelled design; GPU 9 stays out of the list while M7 Lite's look needs it);
#   3. MEMLM is not run here: `bioassess_r3_memlm_lanes_18.sh` runs it in two lanes (lead ruling of 2026-12-08), with
#      its diatom variants (lead rulings B7, B7a);
#   4. per track (F-A, F-T): every reference, and every item-6 base with its single changes (variant protocol);
#      F-Z: the "+rd" single changes (they need the units) and any final target the pre-G4 run did not cover;
#   5. (not in this launcher) per track: the tables, the combinations, the tuned GBMs' proxy variants and the
#      region-offset model, after the B-stage fixes.
#   6. when the references are done, the UK worker x2 resumes (lead: after the references, not ahead of them; M-4:
#      one unit per pass, killed after 175 minutes).
# `decide` and the candidate tables are run by hand after G5.
# Usage (detached by the caller with setsid nohup): SENTINEL_GPUS=<cards> bioassess_r3_postg4_18.sh <codepin_sha256>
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
n_cpu() {      # M5 CPU-only workers: the UK / French loops, the python steps of the launchers, and a refs pass whose
  local a b c  # loop has gone (its timeout wrapper re-parented to init; review D1). GPU loops excluded.
  a=$(pgrep -fc '^bash [^ ]*bioassess_r3_(ukdev|fdev)_loop\.sh ')
  b=$(pgrep -fc "^$PY -B [^ ]*(bioassess_f_memlm_fdev\.py (run|choose-form)|bioassess_f_extract_chemistry\.py|bioassess_f_chunk_plan\.py|bioassess_f_fdev\.py (design|table|variant-plan|region-offset))")
  c=$(ps -eo ppid=,args= | awk '$1 == 1 && $2 == "timeout" && /bioassess_f_(ukdev|fdev)\.py refs/' | wc -l)
  echo $(( a + b + c ))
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
echo "$(date -Is) postg4_18 start pid $$ codepin ${SHA:0:12} gpus $SENTINEL_GPUS; waiting for a CPU slot" >> "$FL"
step() { echo "$(date -Is) postg4_18 $1" >> "$FL"; shift; wait_slot; CUDA_VISIBLE_DEVICES="" timeout -k 120 6900 \
         nice -n 10 "$@" >> "$LOG" 2>&1 || { echo "$(date -Is) postg4_18 FAILED: $*" >> "$FL"; exit 1; }; }
UNLOCKED=$("$PY" -B -c "from sentinel.models.bioassess import ftrack as F; print(F.unlocked_dir())")
if "$PY" -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get('chemistry') == 'full' else 1)" \
     "$UNLOCKED/EXTRACT_full.json" 2> /dev/null; then
  echo "$(date -Is) postg4_18 chemistry: the full extraction after G4 is recorded ($UNLOCKED/EXTRACT_full.json); skipped" >> "$FL"
else
  step "chemistry" "$PY" -B "$REPO/scripts/data/bioassess_f_extract_chemistry.py" --codepin-sha "$SHA"
fi
if [ -s "$OUTD/design_labelled.json" ] && [ -s "$OUTD/design_labelled.pkl" ]; then
  echo "$(date -Is) postg4_18 labelled design: built under addendum_17b ($OUTD/design_labelled.json); skipped" >> "$FL"
else
  step "labelled design" "$PY" -B "$S" design --form labelled --codepin-sha "$SHA"
fi
CP="$OUTD/chunk_plan.json"
if [ -s "$CP" ]; then
  echo "$(date -Is) postg4_18 chunk plan: built under addendum_17b ($CP); skipped" >> "$FL"
else
  step "chunk plan" "$PY" -B "$REPO/scripts/eval/bioassess_f_chunk_plan.py" --codepin-sha "$SHA"
fi
ch() { "$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['plan'][sys.argv[2]]['chunk_epochs'])" "$CP" "$1"; }
C2=$(ch ma_full); C3=$(ch ma_full_rc); C1=$(ch ma_inv); C4=$(ch ma_full_noattn); C9=$(ch ma_full_st)
echo "$(date -Is) postg4_18 chunk epochs: #1 $C1 #2 $C2 #3 $C3 #4' $C4 #9 $C9" >> "$FL"

# A GPU job starts only when no pass of the same fit runs (an addendum_17b pass finishing after the switchover).
lane() { local job w; for job in "$@"; do
  w=$(eval "set -- $job; echo \"ma --track \$3 --recipe \$4 \"")
  while pgrep -f -- "bioassess_f_fdev\.py $w" > /dev/null; do sleep 60; done
  eval "bash $FMA $job"; done; }
# #7 and #10 (p7, p10) predict the French rows from their UK-trained checkpoints; they are not rerun when every
# unit's predictions were stored after the labelled design was built (they were, under addendum_17b, at 18:47-18:48).
fz_done() { local u; for u in G1 G2 G3 G4 G5 G6 G7 G8; do
  [ "$OUTD/pred/F-Z/$1/seed0/$u.parquet" -nt "$OUTD/design_labelled.pkl" ] || return 1; done; }
J7="'p7 $SHA F-Z ma_zs \"\" 100'"; J10="'p10 $SHA F-Z ma_zs_inv \"\" 100'"
fz_done ma_zs && { J7=""; echo "$(date -Is) postg4_18 p7: #7's French predictions are stored for this design; skipped" >> "$FL"; }
fz_done ma_zs_inv && { J10=""; echo "$(date -Is) postg4_18 p10: #10's French predictions are stored for this design; skipped" >> "$FL"; }
setsid nohup bash -c "$(declare -f lane); FMA=$FMA; lane $J7 'a2 $SHA F-A ma_full \"\" $C2'" \
  > /dev/null 2>&1 < /dev/null &
sleep 60
setsid nohup bash -c "$(declare -f lane); FMA=$FMA; lane $J10 'a3 $SHA F-A ma_full_rc \"\" $C3'" \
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
while pgrep -f -- "bioassess_f_fdev\.py refs " > /dev/null; do sleep 60; done   # the addendum_17b refs pass
for T in F-A F-T; do
  wait_slot
  CUDA_VISIBLE_DEVICES="" bash "$FLOOP" "c1_$T" "$SHA" "$T" "$REFS_FA,$(variants @fr rf__community rf__cctx gbm__community gbm__cctx mo_rf__community mo_rf__cctx)" 60 \
    || { echo "$(date -Is) postg4_18 FAILED: c1_$T; report to the lead" >> "$FL"; exit 1; }
  wait_slot
  CUDA_VISIBLE_DEVICES="" bash "$FLOOP" "cb_$T" "$SHA" "$T" bioinfer 60 \
    || { echo "$(date -Is) postg4_18 FAILED: cb_$T; report to the lead" >> "$FL"; exit 1; }
done
wait_slot
RD_FZ=$(for v in rf__community rf__coords rf__nocoords gbm__community gbm__coords gbm__nocoords mo_rf__community mo_rf__coords mo_rf__nocoords; do printf ',%s+rd' "$v"; done)
CUDA_VISIBLE_DEVICES="" bash "$FLOOP" "cz" "$SHA" F-Z "pool_mean,month_clim,rf_geography,nearest_station,wapls2,knn_mat,wapls2_dia,wapls2_2a,knn_mat_dia,knn_mat_2a,idx_ols,idx_ols_geo,idx_rf,idx_rf_geo,b2_rf_zs,b2_lgbm_zs,lgbm_full_tuned__community,lgbm_full_tuned__coords,lgbm_full_tuned__nocoords,lgbm_full_tuned_2a__coords,lgbm_full_tuned_2a__nocoords,bioinfer$(variants @nrsa rf__community rf__coords rf__nocoords gbm__community gbm__coords gbm__nocoords mo_rf__community mo_rf__coords mo_rf__nocoords | sed 's/^/,/')$RD_FZ" 60 \
  || { echo "$(date -Is) postg4_18 FAILED: cz; report to the lead" >> "$FL"; exit 1; }

echo "$(date -Is) postg4_18 CPU part done (the references); x2 resumes" >> "$FL"
wait_slot
CUDA_VISIBLE_DEVICES="" KILL_MIN=175 bash "$REPO/scripts/eval/bioassess_r3_ukdev_loop.sh" x2 "$SHA" \
  lgbm_full_tuned__nocoords,lgbm_full_tuned_2a__nocoords 1
echo "$(date -Is) postg4_18 x2 loop ended; the B-stage fixes (B1-B8) come before the plans, tables and any candidate number" >> "$FL"
