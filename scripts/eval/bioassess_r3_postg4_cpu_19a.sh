#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# The CPU part of the post-G4 run under addendum_19a: the references, then the UK worker x2. Scheduling only.
#
# It replaces `bioassess_r3_postg4_cpu_19.sh` with the same work and order, minus the tuned-GBM references. Those run
# one target per pass in `bioassess_r3_tuned_units_19a.sh`, because one tuned unit (about 5.8 h on F-A) cannot
# finish inside the refs pass kill (lead, 2026-12-09). M5's CPU count comes from `bioassess_r3_cpu_rules_19.sh`. This
# launcher starts no GPU work.
#
# Order:
#   1. per track (F-A, F-T): every reference, and every item-6 base with its single changes (`c1_<T>`), then
#      bio.infer (`cb_<T>`);
#   2. F-Z: the remaining references and the "+rd" single changes (`cz`);
#   3. x2 (M-4: one unit per pass, killed after 175 minutes).
#
# A loop of the same worker that is still running (one that `postg4_18` started) is waited for. Stored work resumes;
# it is never redone. The variant plans, combinations, tuned phase, region-offset models and tables are not in this
# launcher. A worker that exits non-zero stops it (review B5).
#
# Usage (detached by the caller with setsid nohup): bioassess_r3_postg4_cpu_19a.sh <codepin_sha256>
set -u
SHA="$1"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
: "${PY:=/home/bcheng/miniconda3/envs/sentinel2/bin/python}"
FLOOP="$HERE/bioassess_r3_fdev_loop.sh"
: "${RUNS:=${SENTINEL_RUNS:-/home/bcheng/STOCKHOLM/sentinel_runs}}"
FL="$RUNS/bioassess/round3/fdev_r3/loop.log"
MARK="$RUNS/bioassess/round3/fdev_r3/memlm_units_19"           # the MEMLM lanes' markers (base-lane passes)
SLOT_LOCK="$RUNS/bioassess/round3/fdev_r3/.cpu_slot.lock"
# shellcheck source=bioassess_r3_cpu_rules_19.sh
. "$HERE/bioassess_r3_cpu_rules_19.sh"
cd "$REPO" || exit 1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""
mkdir -p "$MARK"
echo "$(date -Is) postg4_cpu_19a start pid $$ codepin ${SHA:0:12}" >> "$FL"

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
worker() {     # $1 worker, $2 track, $3 models: after a running loop of the same worker, under M5's CPU budget
  while pgrep -f "^bash [^ ]*bioassess_r3_fdev_loop\.sh $1 " > /dev/null; do sleep "$POLL"; done
  wait_slot "$MARK" "$SHA" "$SLOT_LOCK"
  CUDA_VISIBLE_DEVICES="" bash "$FLOOP" "$1" "$SHA" "$2" "$3" 60 \
    || { echo "$(date -Is) postg4_cpu_19a FAILED: $1; report to the lead" >> "$FL"; exit 1; }
}
# The tuned-GBM references are in `bioassess_r3_tuned_units_19a.sh` (one target per pass); these lists drop them.
TUNED="f_lgbm_member lgbm_full_tuned_2a__cctx lgbm_full_tuned__community lgbm_full_tuned__cctx lgbm_full_tuned__coords lgbm_full_tuned__nocoords lgbm_full_tuned_2a__coords lgbm_full_tuned_2a__nocoords b2_lgbm_zs"
untuned() {    # $1: a model list; the same list without the tuned-GBM references
  local out="" x
  IFS=, read -r -a xs <<< "$1"
  for x in "${xs[@]}"; do case " $TUNED " in *" $x "*) ;; *) out="$out,$x" ;; esac; done
  echo "${out#,}"
}
REFS_FA=pool_mean,month_clim,rf_geography,nearest_station,wapls2,knn_mat,wapls2_dia,wapls2_2a,knn_mat_dia,knn_mat_2a,idx_delivered_ols,idx_delivered_ols_geo,idx_delivered_rf,idx_delivered_rf_geo,f_rf_member,f_lgbm_member,lgbm_full_tuned_2a__cctx,lgbm_full_tuned__community,lgbm_full_tuned__cctx
for T in F-A F-T; do
  worker "c1_$T" "$T" "$(untuned "$REFS_FA,$(variants @fr rf__community rf__cctx gbm__community gbm__cctx mo_rf__community mo_rf__cctx)")"
  worker "cb_$T" "$T" bioinfer
done
RD_FZ=$(for v in rf__community rf__coords rf__nocoords gbm__community gbm__coords gbm__nocoords mo_rf__community mo_rf__coords mo_rf__nocoords; do printf ',%s+rd' "$v"; done)
worker cz F-Z "$(untuned "pool_mean,month_clim,rf_geography,nearest_station,wapls2,knn_mat,wapls2_dia,wapls2_2a,knn_mat_dia,knn_mat_2a,idx_ols,idx_ols_geo,idx_rf,idx_rf_geo,b2_rf_zs,b2_lgbm_zs,lgbm_full_tuned__community,lgbm_full_tuned__coords,lgbm_full_tuned__nocoords,lgbm_full_tuned_2a__coords,lgbm_full_tuned_2a__nocoords,bioinfer$(variants @nrsa rf__community rf__coords rf__nocoords gbm__community gbm__coords gbm__nocoords mo_rf__community mo_rf__coords mo_rf__nocoords | sed 's/^/,/')$RD_FZ")"

echo "$(date -Is) postg4_cpu_19a CPU part done (the references); x2 resumes" >> "$FL"
while pgrep -f "^bash [^ ]*bioassess_r3_ukdev_loop\.sh x2 " > /dev/null; do sleep "$POLL"; done
wait_slot "$MARK" "$SHA" "$SLOT_LOCK"
CUDA_VISIBLE_DEVICES="" KILL_MIN=175 bash "$HERE/bioassess_r3_ukdev_loop.sh" x2 "$SHA" \
  lgbm_full_tuned__nocoords,lgbm_full_tuned_2a__nocoords 1
echo "$(date -Is) postg4_cpu_19a x2 loop ended" >> "$FL"
