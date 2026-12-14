#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# The tuned B1 members of our ensembles, ONE TARGET PER PASS, one LANE per invocation (addendum_20; lead rulings of
# 2026-12-09, rows cd0b3e328877 and da4d6bb7c3a4: the B1 members stay as fixed components of #6 `ens_f` and #8
# `ens_zs` and of the matched controls, fitted only as those need). This is the mechanism of the withdrawn
# addendum_19a, applied to the two tuned members only. No model, grid, inner CV, seed or feature changes.
#
# Why: one tuned unit (24 settings × 3 inner folds per target, 6 targets) takes about 5.8 h on F-A at 4 threads.
# That cannot finish inside the refs pass kill (115 min), and `refs` stores a unit only after all its targets.
# One target per pass is about one hour, inside the kill. Each target is tuned and fitted on its own (the same call
# as in a full pass), so a per-target pass stores exactly what a full pass stores for that target.
#
# Work items: (track, model, target):
#   - F-A and F-T: f_lgbm_member (#6's tuned member);
#   - F-Z: b2_lgbm_zs (#8's tuned member, on the French F-Z rows).
# Targets: the final targets of each track (G4 split file).
# Each pass is the command `bioassess_r3_fdev_loop.sh` runs with its TARGETS argument:
#   refs --track T --models M --targets t --threads 4 --max-minutes 60
# The lane runs it itself, so that it can resume a pass killed at the limit (124); fdev_loop stops on 124.
# `refs` fits only the units whose file lacks the target, so every pass resumes. An item is done when `refs` exits 0,
# i.e. when every unit's file holds the target. A unit counts as stored for G5 only when its file holds every target
# (`stored`, review B4).
#
# Claims: a lane works on one (track, model) at a time and holds its claim while it runs one of its targets, so two
# targets of the same model never run at once. That matters because `refs` rewrites a unit's prediction file with
# the targets it adds. Different models and tracks run in parallel. Takeover, failure and the CPU rules are those
# of `bioassess_r3_memlm_units_19.sh`:
# - claims are atomic (mkdir), with the lane's pid and its pass's pid;
# - a dead lane's claim is taken over by one lane, once its pass has also ended; the item resumes;
# - exits 3 and 124 resume; any other exit marks the item failed, stops the lane, and is reported to the lead;
# - passes are `nice -n 10`, 4 threads, at most 60 min of units, killed after 115; CPU only.
#
# Lanes T1..T6 (cap 6):
#   base   M5's own budget (`bioassess_r3_cpu_rules_19.sh`); the pass is counted by a live marker in the MEMLM
#          lanes' marker folder, where M5's base workers are counted;
#   extra  lanes the lead allocates: a lane starts only below load 60 and stops above 80 at a pass boundary.
#
# Usage (detached by the caller with setsid nohup): bioassess_r3_member_units_20.sh <codepin_sha256> <T1..T6> <base|extra>
# Tests override PY, S, RUNS, MARK, BASE_MARK, FL, LOG, LOADAVG_FILE, POLL, KILL_S, TRACK_TARGETS_FA,
# TRACK_TARGETS_FT, TRACK_TARGETS_FZ, TUNED_FAFT and TUNED_FZ; production uses the defaults.
set -u
SHA="$1"; LANE="$2"; MODE="$3"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
: "${PY:=/home/bcheng/miniconda3/envs/sentinel2/bin/python}"
: "${S:=$HERE/bioassess_f_fdev.py}"
: "${RUNS:=${SENTINEL_RUNS:-/home/bcheng/STOCKHOLM/sentinel_runs}}"
: "${FL:=$RUNS/bioassess/round3/fdev_r3/loop.log}"
: "${LOG:=$RUNS/bioassess/round3/fdev_r3/member_lanes.log}"
: "${MARK:=$RUNS/bioassess/round3/fdev_r3/member_units_20}"
: "${BASE_MARK:=$RUNS/bioassess/round3/fdev_r3/memlm_units_19}"     # where M5's base workers are counted
: "${SLOT_LOCK:=$RUNS/bioassess/round3/fdev_r3/.cpu_slot.lock}"
: "${KILL_S:=6900}"
: "${TUNED_FAFT:=f_lgbm_member}"
: "${TUNED_FZ:=b2_lgbm_zs}"
# shellcheck source=bioassess_r3_cpu_rules_19.sh
. "$HERE/bioassess_r3_cpu_rules_19.sh"

case "$LANE" in T[1-6]) ;; *) echo "lane $LANE: the lanes are T1..T6 (cap 6)" >&2; exit 2 ;; esac
case "$MODE" in base|extra) ;; *) echo "mode $MODE: base or extra" >&2; exit 2 ;; esac
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
mkdir -p "$MARK" "$BASE_MARK" || exit 1
exec 8>"$MARK/lane_$LANE.lock"
flock -n 8 || { echo "lane $LANE is already running" >&2; exit 2; }
cd "$REPO" || exit 1
log() { echo "$(date -Is) members_20 $LANE $*" >> "$FL"; }

targets_of() { # the final targets of a track (G4 split file)
  "$PY" -B -c "import importlib.util, sys
spec = importlib.util.spec_from_file_location('fdev_runner', sys.argv[1]); R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R); print(' '.join(R.track_targets(sys.argv[2], 'labelled')))" "$S" "$1"
}
read -r -a TFA <<< "${TRACK_TARGETS_FA-$(targets_of F-A)}"
read -r -a TFT <<< "${TRACK_TARGETS_FT-$(targets_of F-T)}"
read -r -a TFZ <<< "${TRACK_TARGETS_FZ-$(targets_of F-Z)}"
read -r -a MFAFT <<< "$TUNED_FAFT"
read -r -a MFZ <<< "$TUNED_FZ"

items() { local m t
  for m in "${MFAFT[@]}"; do for t in "${TFA[@]}"; do echo "F-A $m $t"; done; done
  for m in "${MFAFT[@]}"; do for t in "${TFT[@]}"; do echo "F-T $m $t"; done; done
  for m in "${MFZ[@]}"; do for t in "${TFZ[@]}"; do echo "F-Z $m $t"; done; done; }
item_id() { echo "$1_$2_$3"; }

done_() { [ -e "$MARK/done_$1" ]; }
alive() {      # a running process (a zombie is gone)
  [ -n "$1" ] && kill -0 "$1" 2> /dev/null && [ "$(awk '{print $3}' "/proc/$1/stat" 2> /dev/null)" != Z ]
}
held() {       # the item's claim is held by a live lane or a live pass (or is being written)
  local d="$MARK/claim_$1" lp pp
  [ -d "$d" ] || return 1
  if [ ! -s "$d/owner" ]; then                       # being written; after a minute, a lane that died at once
    local mt
    mt=$(stat -c %Y "$d" 2> /dev/null) || return 0   # vanished or replaced meanwhile: held (the next scan sees)
    [ $(( $(date +%s) - mt )) -lt 60 ]
    return
  fi
  lp=$(cut -d' ' -f2 "$d/owner" 2> /dev/null); pp=$(cat "$d/pass_pid" 2> /dev/null)
  alive "$lp" || alive "$pp"
}
any_held() {
  local d
  for d in "$MARK"/claim_*; do
    [ -d "$d" ] || continue
    held "${d##*/claim_}" && return 0
  done
  return 1
}
claim() {      # atomic; a claim whose lane and pass are gone is taken over by exactly one lane
  local id="$1"
  if mkdir "$MARK/claim_$id" 2> /dev/null; then echo "$LANE $$" > "$MARK/claim_$id/owner"; return 0; fi
  held "$id" && return 1
  local before o
  before=$(cat "$MARK/claim_$id/owner" 2> /dev/null)
  [ -n "$before" ] || return 1
  o="$MARK/orphan_${id}_$$_$(date +%s%N)"
  mv -T "$MARK/claim_$id" "$o" 2> /dev/null || return 1
  if [ "$(cat "$o/owner" 2> /dev/null)" != "$before" ]; then          # not the dead claim judged: put it back
    mv -T "$o" "$MARK/claim_$id" 2> /dev/null
    return 1
  fi
  mkdir "$MARK/claim_$id" 2> /dev/null || return 1
  echo "$LANE $$" > "$MARK/claim_$id/owner"
  log "takes over $id (its lane and pass are gone)"
}

started=0
gate() {       # at every pass boundary, before the pass
  case "$MODE" in
    base) wait_slot "$BASE_MARK" "$SHA" "$SLOT_LOCK" ;;
    extra)
      if [ "$started" -eq 0 ]; then
        wait_start; started=1
      elif above_stop; then
        log "stopped above load 80 ($(load1)); waits for load below 60"
        wait_start
        log "resumes (load $(load1))"
      fi ;;
  esac
}

run_item() {   # $1 id, $2 track, $3 model, $4 target: one-target passes until every unit holds the target
  local id="$1" i rc pid
  for i in $(seq 1 60); do
    gate
    log "$id pass $i"
    timeout -k 120 "$KILL_S" nice -n 10 "$PY" -B "$S" refs --track "$2" --models "$3" --targets "$4" --threads 4 \
      --max-minutes 60 --codepin-sha "$SHA" >> "$LOG" 2>&1 8>&- &
    pid=$!
    echo "$pid" > "$MARK/claim_${2}_${3}/pass_pid"
    [ "$MODE" = base ] && echo "$pid" > "$BASE_MARK/active_base_$LANE"
    wait "$pid"; rc=$?
    rm -f "$BASE_MARK/active_base_$LANE"
    [ "$rc" -eq 0 ] && return 0
    [ "$rc" -eq 124 ] && log "$id pass $i killed at the limit (124); resumed"
    if [ "$rc" -ne 3 ] && [ "$rc" -ne 124 ]; then
      log "FAILED: $id exit $rc; report to the lead"
      touch "$MARK/failed_$id"
      return 1
    fi
  done
  log "FAILED: $id: 60 passes; report to the lead"
  touch "$MARK/failed_$id"
  return 1
}

models() { local m
  for m in "${MFAFT[@]}"; do echo "F-A $m ${TFA[*]}"; done
  for m in "${MFAFT[@]}"; do echo "F-T $m ${TFT[*]}"; done
  for m in "${MFZ[@]}"; do echo "F-Z $m ${TFZ[*]}"; done; }
SRE=$(basename "$S" | sed 's/\./\\./g')
log "start pid $$ mode $MODE codepin ${SHA:0:12}; F-A/F-T ${MFAFT[*]} | F-Z ${MFZ[*]}"
while :; do                    # a lane holds one (track, model) and runs its targets in turn, one target per pass;
  next=""; pending=0           # the claim is never released mid-model, so two targets of a model never run at once
  while read -r tr m ts; do
    left=""
    for t in $ts; do done_ "$(item_id "$tr" "$m" "$t")" || left="$left $t"; done
    [ -z "$left" ] && continue
    pending=1
    [ -e "$MARK/failed_${tr}_${m}" ] && continue
    # a refs pass of the same model started elsewhere (another launcher) ends first: it rewrites the same unit files
    pgrep -af "^$PY -B [^ ]*$SRE refs --track $tr --models ([^ ]*,)?$m(,[^ ]*)? " > /dev/null && continue
    if claim "${tr}_${m}"; then next="$tr $m"; break; fi
  done < <(models)
  if [ -z "$next" ]; then
    [ "$pending" -eq 0 ] && { log "done"; exit 0; }
    if ls "$MARK"/failed_* > /dev/null 2>&1 && ! any_held; then
      log "stops: failed items remain and no lane is working; report to the lead"
      exit 1
    fi
    sleep "$POLL"; continue
  fi
  read -r tr m <<< "$next"
  while read -r tr2 m2 ts; do [ "$tr2 $m2" = "$tr $m" ] && break; done < <(models)
  for t in $ts; do
    id=$(item_id "$tr" "$m" "$t")
    done_ "$id" && continue                         # stored earlier (a resumed model)
    if run_item "$id" "$tr" "$m" "$t"; then touch "$MARK/done_$id"; else touch "$MARK/failed_${tr}_${m}"; exit 1; fi
  done
done
