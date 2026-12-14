#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# MEMLM (authors' code) on every confirmatory cell of the G4 power file, in two CPU lanes, under addendum_18. It
# replaces `bioassess_r3_memlm_lanes_17.sh` and adds MEMLM's two diatom variants (lead ruling B7, row 3e6181336374, and
# its clarification B7a, row 0ac9b177fc94; rulings §2.3): `dia` (diatom-trained, diatom-only rows included) and `2a`
# (both assemblages), each in the D-4 form chosen on F-A, with the invertebrate variant as the fallback of the rows
# lacking the assemblage. MEMLMc is not compared (M-1).
# Work items, each claimed by one lane only (an atomic `mkdir`), so no cell is fitted twice:
#   1. F-A, invertebrate variant: (proportion, t) and (hellinger, t) for every confirmatory F-A target (D-4);
#   2. `choose-form` on F-A (once all of 1 is stored; registered, review B9);
#   3. in the chosen form: (F-A, dia, t), (F-A, 2a, t); (F-T, inv, t), (F-T, dia, t), (F-T, 2a, t) for every
#      confirmatory F-T target; (F-Z, inv), (F-Z, dia), (F-Z, 2a) over every confirmatory F-Z target. A variant item
#      waits until the invertebrate item of its track and target is stored (it is the fallback).
# Items done or partly done earlier (under `bioassess_r3_memlm_lanes_17.sh`) resume: stored cells and finished units
# skip themselves. The order follows the dependencies: the invertebrate variant first (the D-4 choice and the
# fallback), then the variants of each F-A target, then each F-T target's three variants, then F-Z's. The cost the
# 17c probes measure sets only the schedule (B7): the lanes and the projected finish. Lane M1 starts when the
# addendum_17b MEMLM pass has ended; lane M2 when w1 is done. Every pass is resumable, at most 90 minutes,
# `nice -n 10`, 4 threads, under the post-G4 launcher's CPU rule and lock; a pass killed at the limit (124) resumes
# (review A6).
# Usage (detached by the caller with setsid nohup): bioassess_r3_memlm_lanes_18.sh <codepin_sha256>
set -u
SHA="$1"
REPO=/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM
PY=/home/bcheng/miniconda3/envs/sentinel2/bin/python
S="$REPO/scripts/eval/bioassess_f_fdev.py"
MEM="$REPO/scripts/eval/bioassess_f_memlm_fdev.py"
RUNS="${SENTINEL_RUNS:-/home/bcheng/STOCKHOLM/sentinel_runs}"
FL="$RUNS/bioassess/round3/fdev_r3/loop.log"
UL="$RUNS/bioassess/round3/ukdev_r3/loop.log"
LOG="$RUNS/bioassess/round3/fdev_r3/memlm_lanes.log"
OUTD="$RUNS/bioassess/f_track/fdev_r3"
MARK="$RUNS/bioassess/round3/fdev_r3/memlm_items_18"
SLOT_LOCK="$RUNS/bioassess/round3/fdev_r3/.cpu_slot.lock"
CHOSEN="$OUTD/memlm/chosen_form_memlm.json"
cd "$REPO" || exit 1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""
[ -e "$MARK" ] && { echo "$(date -Is) memlm_18: $MARK exists (a run of this launcher already started); refusing" >> "$FL"; exit 1; }
mkdir -p "$MARK"

n_cpu() {      # M5 CPU-only jobs: the UK / French loops, the python steps of the launchers, a refs pass whose loop
  local a b c  # has gone (review D1)
  a=$(pgrep -fc '^bash [^ ]*bioassess_r3_(ukdev|fdev)_loop\.sh ')
  b=$(pgrep -fc "^$PY -B [^ ]*(bioassess_f_memlm_fdev\.py (run|choose-form)|bioassess_f_extract_chemistry\.py|bioassess_f_chunk_plan\.py|bioassess_f_fdev\.py (design|table|variant-plan|region-offset))")
  c=$(ps -eo ppid=,args= | awk '$1 == 1 && $2 == "timeout" && /bioassess_f_(ukdev|fdev)\.py refs/' | wc -l)
  echo $(( a + b + c ))
}
wait_slot() {  # the post-G4 launcher's rule and lock: one waiter at a time, held 30 s after a slot is found
  exec 9>"$SLOT_LOCK"
  flock 9
  while :; do
    awk -v l="$(cut -d' ' -f1 /proc/loadavg)" -v n="$(n_cpu)" 'BEGIN { exit !((l < 60 && n < 3) || (l >= 60 && n < 2)) }' && break
    sleep 60
  done
  ( sleep 30; flock -u 9 ) &
  exec 9>&-
}
conf_of() {    # the confirmatory targets of a track (G4 power file), as target columns
  "$PY" -B -c "import importlib.util, sys
spec = importlib.util.spec_from_file_location('fdev_runner', sys.argv[1]); R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R); print(' '.join(R.confirmatory_targets(sys.argv[2])))" "$S" "$1"
}
mrun() {       # $1 lane, $2 track, $3 form, $4 variant, $5 targets (comma list): resumable passes
  local i rc
  for i in $(seq 1 120); do
    wait_slot
    echo "$(date -Is) memlm_18 $1 $2 $4 $3 $5 pass $i" >> "$FL"
    timeout -k 120 6900 nice -n 10 "$PY" -B "$MEM" run --track "$2" --method memlm --form "$3" --variant "$4" \
      --targets "$5" --max-minutes 90 --codepin-sha "$SHA" >> "$LOG" 2>&1
    rc=$?
    [ "$rc" -eq 0 ] && return 0
    [ "$rc" -eq 124 ] && echo "$(date -Is) memlm_18 $1 pass $i killed at the limit (124); resumed (review A6)" >> "$FL"
    [ "$rc" -ne 3 ] && [ "$rc" -ne 124 ] && { echo "$(date -Is) memlm_18 $1 FAILED: $2 $4 $3 $5 exit $rc; report to the lead" >> "$FL"; return 1; }
  done
  echo "$(date -Is) memlm_18 $1: 120 passes reached on $2 $4 $3 $5; report to the lead" >> "$FL"
  return 1
}
claim() { mkdir "$MARK/claim_$1" 2> /dev/null; }   # atomic: exactly one lane gets each item
item_id() { echo "$1_$2_$3_$4" | tr ',' '+'; }     # track, variant, form, targets

read -r -a FA <<< "$(conf_of F-A)"; read -r -a FT <<< "$(conf_of F-T)"; read -r -a FZ <<< "$(conf_of F-Z)"
[ "${#FA[@]}" -gt 0 ] || { echo "$(date -Is) memlm_18: no confirmatory F-A cell; report to the lead" >> "$FL"; exit 1; }
FZL=$(IFS=,; echo "${FZ[*]}")
echo "$(date -Is) memlm_18 start pid $$ codepin ${SHA:0:12}; F-A ${FA[*]} | F-T ${FT[*]:-none} | F-Z ${FZ[*]:-none}" >> "$FL"

run_item() {   # $1 lane, $2 track, $3 variant, $4 form, $5 targets: claim, (variants: wait for the fallback), run
  local id; id=$(item_id "$2" "$3" "$4" "$5")
  claim "$id" || return 0
  if [ "$3" != "inv" ]; then
    until [ -e "$MARK/done_$(item_id "$2" inv "$4" "$5")" ]; do sleep 60; done
  fi
  mrun "$1" "$2" "$4" "$3" "$5" || return 1
  touch "$MARK/done_$id"
}

lane() {       # $1 lane name
  local t form
  for t in "${FA[@]}"; do
    for form in proportion hellinger; do run_item "$1" F-A inv "$form" "$t" || return 1; done
  done
  for t in "${FA[@]}"; do for form in proportion hellinger; do
    until [ -e "$MARK/done_$(item_id F-A inv "$form" "$t")" ]; do sleep 60; done
  done; done
  if claim choose; then
    wait_slot
    echo "$(date -Is) memlm_18 $1 choose-form F-A" >> "$FL"
    timeout -k 120 6900 nice -n 10 "$PY" -B "$MEM" choose-form --method memlm --track F-A \
      --targets "$(IFS=,; echo "${FA[*]}")" --codepin-sha "$SHA" >> "$LOG" 2>&1 \
      || { echo "$(date -Is) memlm_18 $1 FAILED: choose-form; report to the lead" >> "$FL"; return 1; }
    touch "$MARK/done_choose"
  fi
  until [ -e "$MARK/done_choose" ]; do sleep 60; done
  form=$("$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['form'])" "$CHOSEN")
  for t in "${FA[@]}"; do run_item "$1" F-A dia "$form" "$t" || return 1; run_item "$1" F-A 2a "$form" "$t" || return 1; done
  for t in "${FT[@]}"; do
    run_item "$1" F-T inv "$form" "$t" || return 1
    run_item "$1" F-T dia "$form" "$t" || return 1
    run_item "$1" F-T 2a "$form" "$t" || return 1
  done
  if [ -n "$FZL" ]; then
    for v in inv dia 2a; do run_item "$1" F-Z "$v" "$form" "$FZL" || return 1; done
  fi
  echo "$(date -Is) memlm_18 $1 done (form $form)" >> "$FL"
}

U0=$(( $(wc -l < "$UL") + 1 ))
while pgrep -f "^$PY -B [^ ]*bioassess_f_memlm_fdev\.py (run|choose-form)" > /dev/null; do sleep 60; done  # 17's pass
lane M1 &
( until tail -n +"$U0" "$UL" | grep -q "^[^ ]* w1 done$"; do sleep 120; done
  echo "$(date -Is) memlm_18: w1 is done; lane M2 starts in its slot" >> "$FL"
  lane M2 ) &
wait
echo "$(date -Is) memlm_18 end" >> "$FL"
