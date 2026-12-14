#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# MEMLM (the authors' code) on every confirmatory cell, one LANE per invocation, with per-unit work items
# (addendum_19; this copy, addendum_20, closes a race: an item finished by one lane between another lane's "not done"
# check and its claim is never run twice, because a lane re-checks the done marker after every successful claim;
# this copy, addendum_20a, only names itself memlm_20b in the loop log, where addendum_20's copy still wrote memlm_19). The lead (2026-12-08) asked for scheduling only: MEMLM's model code, inputs, forms and variants are
# unchanged. It replaces `bioassess_r3_memlm_lanes_18.sh`, whose items were whole targets (8 fits each), so that up to
# 6 lanes can share the work.
#
# Work items, in this order. A lane takes the first item that is not done, not failed, not held by a live lane or
# pass, and whose dependencies are done:
#   A. F-A, invertebrate variant, both D-4 forms: (proportion | hellinger, t, g) for every confirmatory F-A target t
#      and every unit g;
#   choose: `choose-form` on F-A (registered, review B9), once every item of A is done;
#   B. in the chosen form:
#      - (F-T, inv, t, g);
#      - (F-A, dia | 2a, t, g);
#      - (F-T, dia | 2a, t, g);
#      - (F-Z, inv, t) and then (F-Z, dia | 2a, t), on unit `all`.
#      A variant item waits for the invertebrate item of the same track, target and unit, which is its fallback
#      (lead rulings B7 and B7a; the runner refuses otherwise).
#
# Claims and resumes:
# - A claim is an atomic `mkdir`. It records the lane and its pid, and the pid of the pass it runs. So no unit is
#   ever fitted by two passes at once.
# - A pass stopped by its deadline (3) or killed at the limit (124) is resumed by the same lane.
# - A claim whose lane and pass have both gone, with its item not done, is taken over by exactly one lane (an atomic
#   rename). A killed lane's unit therefore resumes. The runner skips finished units, so a resumed cell refits only
#   its missing units.
# - A non-zero exit other than 3 or 124 marks the item failed and stops the lane; the lead is told.
#
# Passes are at most 90 minutes, killed after 115, `nice -n 10`, 4 threads, CPU only (CUDA_VISIBLE_DEVICES is empty).
#
# Lanes M1..M6 (the cap is 6). One process per lane name; a lane lock refuses a second copy. Modes:
#   base           M5's own lanes, under M5's CPU budget (`bioassess_r3_cpu_rules_19.sh`);
#   base-after-w1  as base, from the end of the UK worker w1 (w1's slot; lead);
#   extra          lanes the lead allocates outside M5's budget: a lane starts only below load 60 and stops above 80
#                  at a pass boundary, until the load is below 60 again.
# Passes of MEMLM launchers under other code pins must end before this lane's first item, so no cell is fitted twice.
#
# Usage (detached by the caller with setsid nohup):
#   bioassess_r3_memlm_units_20b.sh <codepin_sha256> <M1..M6> <base|base-after-w1|extra>
# Tests override PY, MEM, RUNS, MARK, FL, UL, LOG, OUTD, CHOSEN, LOADAVG_FILE, POLL, KILL_S, CONF_FA, CONF_FT,
# CONF_FZ and UNITS; production uses the defaults.
set -u
SHA="$1"; LANE="$2"; MODE="$3"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
: "${PY:=/home/bcheng/miniconda3/envs/sentinel2/bin/python}"
: "${MEM:=$HERE/bioassess_f_memlm_fdev.py}"
: "${RUNS:=${SENTINEL_RUNS:-/home/bcheng/STOCKHOLM/sentinel_runs}}"
: "${FL:=$RUNS/bioassess/round3/fdev_r3/loop.log}"
: "${UL:=$RUNS/bioassess/round3/ukdev_r3/loop.log}"
: "${LOG:=$RUNS/bioassess/round3/fdev_r3/memlm_lanes.log}"
: "${OUTD:=$RUNS/bioassess/f_track/fdev_r3}"
: "${MARK:=$RUNS/bioassess/round3/fdev_r3/memlm_units_19}"
: "${SLOT_LOCK:=$RUNS/bioassess/round3/fdev_r3/.cpu_slot.lock}"
: "${CHOSEN:=$OUTD/memlm/chosen_form_memlm.json}"
: "${KILL_S:=6900}"
# shellcheck source=bioassess_r3_cpu_rules_19.sh
. "$HERE/bioassess_r3_cpu_rules_19.sh"

case "$LANE" in M[1-6]) ;; *) echo "lane $LANE: the lanes are M1..M6 (cap 6)" >&2; exit 2 ;; esac
case "$MODE" in base|base-after-w1|extra) ;; *) echo "mode $MODE: base, base-after-w1 or extra" >&2; exit 2 ;; esac
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
mkdir -p "$MARK" || exit 1
exec 8>"$MARK/lane_$LANE.lock"
flock -n 8 || { echo "lane $LANE is already running" >&2; exit 2; }
cd "$REPO" || exit 1
log() { echo "$(date -Is) memlm_20b $LANE $*" >> "$FL"; }   # addendum_20a: was memlm_19

conf_of() {    # the confirmatory targets of a track (G4 power file), as target columns
  "$PY" -B -c "import importlib.util, sys
spec = importlib.util.spec_from_file_location('fdev_runner', sys.argv[1]); R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R); print(' '.join(R.confirmatory_targets(sys.argv[2])))" "$HERE/bioassess_f_fdev.py" "$1"
}
read -r -a FA <<< "${CONF_FA-$(conf_of F-A)}"
read -r -a FT <<< "${CONF_FT-$(conf_of F-T)}"
read -r -a FZ <<< "${CONF_FZ-$(conf_of F-Z)}"
read -r -a UNITS <<< "${UNITS-$("$PY" -c "import json, sys; print(' '.join(json.load(open(sys.argv[1]))['units']))" "$OUTD/design_labelled.json")}"
[ "${#FA[@]}" -gt 0 ] && [ "${#UNITS[@]}" -gt 0 ] || { log "no confirmatory F-A cell or no unit; report to the lead"; exit 1; }

item_id() { echo "$1_$2_$3_$4_$5"; }               # track, variant, form, target, unit
items_a() { local t g f; for t in "${FA[@]}"; do for g in "${UNITS[@]}"; do for f in proportion hellinger; do
  echo "F-A inv $f $t $g"; done; done; done; }
items_b() { local f="$1" t g v
  for t in "${FT[@]}"; do for g in "${UNITS[@]}"; do echo "F-T inv $f $t $g"; done; done
  for t in "${FA[@]}"; do for g in "${UNITS[@]}"; do for v in dia 2a; do echo "F-A $v $f $t $g"; done; done; done
  for t in "${FT[@]}"; do for g in "${UNITS[@]}"; do for v in dia 2a; do echo "F-T $v $f $t $g"; done; done; done
  for t in "${FZ[@]}"; do echo "F-Z inv $f $t all"; done
  for t in "${FZ[@]}"; do for v in dia 2a; do echo "F-Z $v $f $t all"; done; done; }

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
any_held() {   # some claim is held by a live lane or pass (other than this lane's own finished ones)
  local d
  for d in "$MARK"/claim_*; do
    [ -d "$d" ] || continue
    done_ "${d##*/claim_}" && continue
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
  mv -T "$MARK/claim_$id" "$o" 2> /dev/null || return 1                 # one lane wins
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
    base|base-after-w1) wait_slot "$MARK" "$SHA" "$SLOT_LOCK" ;;
    extra)                                          # starts only below 60; above 80 it stops until below 60
      if [ "$started" -eq 0 ]; then
        wait_start; started=1
      elif above_stop; then
        log "stopped above load 80 ($(load1)); waits for load below 60"
        wait_start
        log "resumes (load $(load1))"
      fi ;;
  esac
}

run_item() {   # $1 id; $2.. runner arguments: resumable passes until the item is stored
  local id="$1" i rc pid; shift
  for i in $(seq 1 120); do
    gate
    log "$id pass $i"
    timeout -k 120 "$KILL_S" nice -n 10 "$PY" -B "$MEM" "$@" >> "$LOG" 2>&1 8>&- &   # the pass never holds the lane lock
    pid=$!
    echo "$pid" > "$MARK/claim_$id/pass_pid"
    [ "$MODE" != extra ] && echo "$pid" > "$MARK/active_base_$LANE"
    wait "$pid"; rc=$?
    rm -f "$MARK/active_base_$LANE"
    [ "$rc" -eq 0 ] && return 0
    [ "$rc" -eq 124 ] && log "$id pass $i killed at the limit (124); resumed (review A6)"
    if [ "$rc" -ne 3 ] && [ "$rc" -ne 124 ]; then
      log "FAILED: $id exit $rc; report to the lead"
      touch "$MARK/failed_$id"
      return 1
    fi
  done
  log "FAILED: $id: 120 passes; report to the lead"
  touch "$MARK/failed_$id"
  return 1
}

if [ "$MODE" = base-after-w1 ]; then
  U0=$(( $( [ -e "$UL" ] && wc -l < "$UL" || echo 0) + 1 ))
  log "waits for w1's end (its slot)"
  until [ -e "$UL" ] && tail -n +"$U0" "$UL" | grep -q "^[^ ]* w1 done$"; do sleep "$POLL"; done
fi
MEMRE=$(basename "$MEM" | sed 's/\./\\./g')
until ! pgrep -af "^$PY -B [^ ]*$MEMRE (run|choose-form)" | grep -q -v -- "--codepin-sha $SHA"; do
  sleep "$POLL"                                     # a pass of an earlier MEMLM launcher must end first
done
log "start pid $$ mode $MODE codepin ${SHA:0:12}; F-A ${FA[*]} | F-T ${FT[*]:-none} | F-Z ${FZ[*]:-none} | units ${UNITS[*]}"

while :; do
  next=""; pending=0
  form=""; [ -e "$MARK/done_choose" ] && form=$("$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['form'])" "$CHOSEN")
  all_a=1
  while read -r tr v f t g; do
    id=$(item_id "$tr" "$v" "$f" "$t" "$g")
    done_ "$id" && continue
    all_a=0; pending=1
    [ -e "$MARK/failed_$id" ] && continue
    if claim "$id"; then
      done_ "$id" && continue                       # finished by another lane meanwhile (addendum_20)
      next="$tr $v $f $t $g"; break
    fi
  done < <(items_a)
  if [ -z "$next" ] && [ "$all_a" -eq 1 ] && [ ! -e "$MARK/done_choose" ]; then
    pending=1
    if [ ! -e "$MARK/failed_choose" ] && claim choose && [ ! -e "$MARK/done_choose" ]; then
      run_item choose choose-form --method memlm --track F-A --targets "$(IFS=,; echo "${FA[*]}")" \
        --codepin-sha "$SHA" || exit 1
      touch "$MARK/done_choose"
      continue
    fi
  fi
  if [ -z "$next" ] && [ -n "$form" ]; then
    while read -r tr v f t g; do
      id=$(item_id "$tr" "$v" "$f" "$t" "$g")
      done_ "$id" && continue
      pending=1
      [ -e "$MARK/failed_$id" ] && continue
      [ "$v" != inv ] && ! done_ "$(item_id "$tr" inv "$f" "$t" "$g")" && continue    # B7: the fallback first
      if claim "$id"; then
        done_ "$id" && continue                     # finished by another lane meanwhile (addendum_20)
        next="$tr $v $f $t $g"; break
      fi
    done < <(items_b "$form")
  fi
  if [ -z "$next" ]; then
    [ "$pending" -eq 0 ] && [ -e "$MARK/done_choose" ] && { log "done"; exit 0; }
    if ls "$MARK"/failed_* > /dev/null 2>&1 && ! any_held; then   # only failed items, or items waiting on them
      log "stops: failed items remain and no lane is working; report to the lead"
      exit 1
    fi
    sleep "$POLL"; continue
  fi
  read -r tr v f t g <<< "$next"
  id=$(item_id "$tr" "$v" "$f" "$t" "$g")
  U=(); [ "$tr" != F-Z ] && U=(--units "$g")
  if run_item "$id" run --track "$tr" --method memlm --form "$f" --variant "$v" --targets "$t" "${U[@]}" \
       --max-minutes 90 --codepin-sha "$SHA"; then
    touch "$MARK/done_$id"
  else
    exit 1
  fi
done
