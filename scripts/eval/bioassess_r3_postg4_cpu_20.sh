#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# The CPU part of the post-G4 run under addendum_20: the published comparators and the untuned B1 members, in base
# slots under M5's budget (`bioassess_r3_cpu_rules_19.sh`). Lead rulings of 2026-12-09 (rows cd0b3e328877,
# da4d6bb7c3a4): the confirmatory comparators are the published methods only (WA-PLS2, kNN-MAT and their variants,
# bio.infer; MEMLM runs in `bioassess_r3_memlm_units_19.sh`). The B1 members stay for our ensembles; the tuned ones
# run one target per pass in `bioassess_r3_member_units_20.sh`. Every other reference model is dropped, with no
# further fitting, and x2 (UK tuned references) stays stopped. No GPU work; no plan, table or region-offset stage.
# Workers, in this order:
#   c1_<T> (F-A, F-T): WA-PLS2 and kNN-MAT with their variants, and f_rf_member;
#   cb_<T>: bio.infer;
#   cz (F-Z): WA-PLS2 and kNN-MAT with their variants, b2_rf_zs, bio.infer.
# Usage (detached by the caller with setsid nohup): bioassess_r3_postg4_cpu_20.sh <codepin_sha256>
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
echo "$(date -Is) postg4_cpu_20 start pid $$ codepin ${SHA:0:12}" >> "$FL"

worker() {     # $1 worker, $2 track, $3 models: after a running loop of the same worker, under M5's CPU budget
  while pgrep -f "^bash [^ ]*bioassess_r3_fdev_loop\.sh $1 " > /dev/null; do sleep "$POLL"; done
  wait_slot "$MARK" "$SHA" "$SLOT_LOCK"
  CUDA_VISIBLE_DEVICES="" bash "$FLOOP" "$1" "$SHA" "$2" "$3" 60 \
    || { echo "$(date -Is) postg4_cpu_20 FAILED: $1; report to the lead" >> "$FL"; exit 1; }
}
PUB=wapls2,knn_mat,wapls2_dia,wapls2_2a,knn_mat_dia,knn_mat_2a          # published, with their variants
for T in F-A F-T; do
  worker "c1_$T" "$T" "$PUB,f_rf_member"
  worker "cb_$T" "$T" bioinfer
done
worker cz F-Z "$PUB,b2_rf_zs,bioinfer"
echo "$(date -Is) postg4_cpu_20 done (published comparators and untuned members)" >> "$FL"
