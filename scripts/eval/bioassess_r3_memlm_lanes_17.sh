#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# MEMLM (authors' code) on every confirmatory cell of the G4 power file, in two CPU lanes, under addendum_17. Final
# ruling M-2 (row 16cb265461d0); lead ruling of 2026-12-08: one MEMLM lane from the end of the post-G4 prep, and w1's
# slot goes to a second MEMLM lane once w1 is done. MEMLMc is not compared (M-1). It replaces
# `bioassess_r3_memlm_lanes_16.sh` (stopped before it claimed any item); the post-G4 launcher of addendum_17 has no
# MEMLM lane of its own. Review A6: a pass ends before the kill (the runner starts a unit only if its longest measured
# unit fits in 90 minutes), and a pass killed anyway (exit 124) is resumed, not counted as a failure.
# Work items, each claimed by one lane only (an atomic `mkdir`), so no cell is fitted twice:
#   F-A: (proportion, t) and (hellinger, t) for every confirmatory F-A target t (D-4: both forms on the measurement
#        track, every unit);
#   then `choose-form` on F-A (once all F-A items are stored; claimed by one lane; the candidate is never read);
#   then the chosen form: (F-T, t) for every confirmatory F-T target, and one F-Z item with every confirmatory F-Z
#        target (one fit per target, unit `all`).
# Lane M1 starts when the post-G4 prep of `bioassess_r3_postg4_17.sh` is done (its "chunk epochs" line); lane M2 when
# w1 is done. Every
# pass is resumable (finished cells and units skip themselves), at most 100 minutes, `nice -n 10`, 4 threads, and
# starts only under the post-G4 launcher's CPU rule and lock: at most 3 M5 CPU-only jobs while the 1-min load is below
# 60, at most 2 above (a job stops above 80 at its next pass boundary).
# Usage (detached by the caller with setsid nohup): bioassess_r3_memlm_lanes_17.sh <codepin_sha256>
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
MARK="$RUNS/bioassess/round3/fdev_r3/memlm_items_17"
SLOT_LOCK="$RUNS/bioassess/round3/fdev_r3/.cpu_slot.lock"
CHOSEN="$OUTD/memlm/chosen_form_memlm.json"
cd "$REPO" || exit 1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""
[ -e "$MARK" ] && { echo "$(date -Is) memlm_17: $MARK exists (a run of this launcher already started); refusing" >> "$FL"; exit 1; }
mkdir -p "$MARK"

n_cpu() {      # M5 CPU-only jobs: the UK / French loops, the python steps of the post-G4 launchers, and a refs pass
  local a b c  # whose loop has gone (review D1)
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
mrun() {       # $1 lane, $2 track, $3 form, $4 targets (comma list): resumable passes of at most 100 minutes
  local i rc
  for i in $(seq 1 80); do
    wait_slot
    echo "$(date -Is) memlm_17 $1 $2 $3 $4 pass $i" >> "$FL"
    timeout -k 120 6900 nice -n 10 "$PY" -B "$MEM" run --track "$2" --method memlm --form "$3" --targets "$4" \
      --max-minutes 90 --codepin-sha "$SHA" >> "$LOG" 2>&1
    rc=$?
    [ "$rc" -eq 0 ] && return 0
    [ "$rc" -eq 124 ] && echo "$(date -Is) memlm_17 $1 pass $i killed at the limit (124); resumed (review A6)" >> "$FL"
    [ "$rc" -ne 3 ] && [ "$rc" -ne 124 ] && { echo "$(date -Is) memlm_17 $1 FAILED: $2 $3 $4 exit $rc; report to the lead" >> "$FL"; return 1; }
  done
  echo "$(date -Is) memlm_17 $1: 80 passes reached on $2 $3 $4; report to the lead" >> "$FL"
  return 1
}
claim() { mkdir "$MARK/claim_$1" 2> /dev/null; }   # atomic: exactly one lane gets each item

U0=$(( $(wc -l < "$UL") + 1 )); F0=$(( $(wc -l < "$FL") + 1 ))     # only log lines written after this start count
echo "$(date -Is) memlm_17 start pid $$ codepin ${SHA:0:12}" >> "$FL"
until tail -n +"$F0" "$FL" | grep -q "postg4_17 chunk epochs"; do sleep 60; done    # the prep is done
read -r -a FA <<< "$(conf_of F-A)"; read -r -a FT <<< "$(conf_of F-T)"; read -r -a FZ <<< "$(conf_of F-Z)"
[ "${#FA[@]}" -gt 0 ] || { echo "$(date -Is) memlm_17: no confirmatory F-A cell; report to the lead" >> "$FL"; exit 1; }
FA_ITEMS=(); for t in "${FA[@]}"; do FA_ITEMS+=("proportion:$t" "hellinger:$t"); done
echo "$(date -Is) memlm_17 items: F-A ${FA_ITEMS[*]} | F-T ${FT[*]:-none} | F-Z ${FZ[*]:-none}" >> "$FL"

lane() {       # $1 lane name
  local it form t z
  for it in "${FA_ITEMS[@]}"; do
    claim "fa_${it/:/_}" || continue
    mrun "$1" F-A "${it%%:*}" "${it#*:}" || return 1
    touch "$MARK/done_fa_${it/:/_}"
  done
  for it in "${FA_ITEMS[@]}"; do until [ -e "$MARK/done_fa_${it/:/_}" ]; do sleep 60; done; done
  if claim choose; then
    wait_slot
    echo "$(date -Is) memlm_17 $1 choose-form F-A" >> "$FL"
    z=$(IFS=,; echo "${FA[*]}")
    timeout -k 120 6900 nice -n 10 "$PY" -B "$MEM" choose-form --method memlm --track F-A --targets "$z" \
      --codepin-sha "$SHA" >> "$LOG" 2>&1 || { echo "$(date -Is) memlm_17 $1 FAILED: choose-form; report to the lead" >> "$FL"; return 1; }
    touch "$MARK/done_choose"
  fi
  until [ -e "$MARK/done_choose" ]; do sleep 60; done
  form=$("$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['form'])" "$CHOSEN")
  for t in "${FT[@]}"; do
    claim "ft_$t" || continue
    mrun "$1" F-T "$form" "$t" || return 1
  done
  if [ "${#FZ[@]}" -gt 0 ] && claim fz; then
    z=$(IFS=,; echo "${FZ[*]}")
    mrun "$1" F-Z "$form" "$z" || return 1
  fi
  echo "$(date -Is) memlm_17 $1 done (form $form)" >> "$FL"
}

lane M1 &
( until tail -n +"$U0" "$UL" | grep -q "^[^ ]* w1 done$"; do sleep 120; done
  echo "$(date -Is) memlm_17: w1 is done; lane M2 starts in its slot" >> "$FL"
  lane M2 ) &
wait
echo "$(date -Is) memlm_17 end" >> "$FL"
