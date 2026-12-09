#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# MEMLM (authors' code) on every confirmatory cell of the G4 power file in TWO CPU lanes (final ruling M-2, row
# 16cb265461d0; lead ruling of 2026-12-08: when w1 finishes, its slot goes to a second MEMLM lane; the French
# references keep their lane, and x2 resumes after them). Launched under addendum_15. MEMLMc is not compared (M-1).
# It takes over from the single MEMLM lane of `bioassess_r3_postg4_14.sh`:
#   0. it waits until w1 is done (the UK loop log says "w1 done") and that lane has started; it then stops the lane's
#      bash (the pass that is running ends at its own unit boundary, at most 100 minutes) and waits for that pass;
#   1. lane M1: F-A, form `proportion`; lane M2: F-A, form `hellinger` (D-4: both forms on the measurement track);
#   2. once both are stored, M1 runs `choose-form` (D-4; the candidate is never read);
#   3. the chosen form on the confirmatory targets of F-T, the targets split between the lanes (M1 the first half of
#      the list, M2 the rest; every unit), then F-Z (one fit per target, unit `all`) on M1.
# The lanes' work never overlaps, so no cell is fitted twice. Every pass is resumable (finished cells and units skip
# themselves), at most 100 minutes, `nice -n 10`, 4 threads, and starts only under the CPU rule shared with the
# post-G4 launcher (one lock file): at most 3 M5 CPU-only jobs while the 1-min load is below 60, at most 2 above.
# Usage (detached by the caller with setsid nohup): bioassess_r3_memlm_lanes_15.sh <codepin_sha256>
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
MARK="$RUNS/bioassess/round3/fdev_r3/memlm_lanes"
SLOT_LOCK="$RUNS/bioassess/round3/fdev_r3/.cpu_slot.lock"
mkdir -p "$MARK"
cd "$REPO" || exit 1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""

n_cpu() {      # M5 CPU-only jobs: the UK / French loops and the python steps of the post-G4 launchers
  local a b
  a=$(pgrep -fc '^bash [^ ]*bioassess_r3_(ukdev|fdev)_loop\.sh ')
  b=$(pgrep -fc "^$PY -B [^ ]*(bioassess_f_memlm_fdev\.py (run|choose-form)|bioassess_f_extract_chemistry\.py|bioassess_f_chunk_plan\.py|bioassess_f_fdev\.py (design|table|variant-plan|region-offset))")
  echo $(( a + b ))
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
spec.loader.exec_module(R); print(','.join(R.confirmatory_targets(sys.argv[2])))" "$S" "$1"
}
mrun() {       # $1 lane, $2 track, $3 form, $4 targets: resumable passes of at most 100 minutes
  local i rc
  for i in $(seq 1 80); do
    wait_slot
    echo "$(date -Is) memlm_15 $1 $2 $3 $4 pass $i" >> "$FL"
    timeout -k 120 6900 nice -n 10 "$PY" -B "$MEM" run --track "$2" --method memlm --form "$3" --targets "$4" \
      --max-minutes 100 --codepin-sha "$SHA" >> "$LOG" 2>&1
    rc=$?
    [ "$rc" -eq 0 ] && return 0
    [ "$rc" -ne 3 ] && { echo "$(date -Is) memlm_15 $1 FAILED: $2 $3 exit $rc; report to the lead" >> "$FL"; return 1; }
  done
  echo "$(date -Is) memlm_15 $1: 80 passes reached on $2 $3; report to the lead" >> "$FL"
  return 1
}

echo "$(date -Is) memlm_15 start pid $$ codepin ${SHA:0:12}; waiting for w1 to finish" >> "$FL"
U0=$(( $(wc -l < "$UL") + 1 ))                      # only UK-log lines written after this start count
until tail -n +"$U0" "$UL" | grep -q "^[^ ]* w1 done$"; do sleep 120; done
until grep -q "postg4_14 memlm F-A" "$FL"; do sleep 120; done       # the post-G4 MEMLM lane has started
for k in $(seq 1 240); do   # stop the post-G4 MEMLM lane's bash: the parent of its running pass, checked to be it
  tp=$(pgrep -f "^timeout -k 120 6900 nice -n 10 $PY -B [^ ]*bioassess_f_memlm_fdev\.py run" | head -n 1)
  if [ -n "$tp" ]; then
    pp=$(ps -o ppid= -p "$tp" | tr -d ' ')
    if [ -n "$pp" ] && grep -q "bioassess_r3_postg4_14.sh" "/proc/$pp/cmdline" 2>/dev/null; then
      kill -TERM "$pp" && echo "$(date -Is) memlm_15: the post-G4 MEMLM lane (pid $pp) stopped; its running pass ends at its unit boundary" >> "$FL"
      break
    fi
  fi
  sleep 30
done
while pgrep -f "^$PY -B [^ ]*bioassess_f_memlm_fdev\.py (run|choose-form)" > /dev/null; do sleep 60; done

CONF_FA=$(conf_of F-A); CONF_FT=$(conf_of F-T); CONF_FZ=$(conf_of F-Z)
IFS=, read -r -a FT <<< "$CONF_FT"
H=$(( (${#FT[@]} + 1) / 2 ))
FT1=$(IFS=,; echo "${FT[*]:0:$H}"); FT2=$(IFS=,; echo "${FT[*]:$H}")
[ -n "$CONF_FA" ] || { echo "$(date -Is) memlm_15: no confirmatory F-A cell; report to the lead" >> "$FL"; exit 1; }
echo "$(date -Is) memlm_15 lanes: F-A $CONF_FA | F-T M1 $FT1 M2 $FT2 | F-Z $CONF_FZ" >> "$FL"
rm -f "$MARK/m1_fa.done" "$MARK/m2_fa.done" "$MARK/m2_ft.done"

lane_m1() {
  mrun M1 F-A proportion "$CONF_FA" || return 1
  touch "$MARK/m1_fa.done"
  until [ -e "$MARK/m2_fa.done" ]; do sleep 60; done
  wait_slot
  echo "$(date -Is) memlm_15 M1 choose-form F-A" >> "$FL"
  timeout -k 120 6900 nice -n 10 "$PY" -B "$MEM" choose-form --method memlm --track F-A --targets "$CONF_FA" \
    --codepin-sha "$SHA" >> "$LOG" 2>&1 || { echo "$(date -Is) memlm_15 M1 FAILED: choose-form" >> "$FL"; return 1; }
  local form
  form=$("$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['form'])" "$OUTD/memlm/chosen_form_memlm.json")
  echo "$(date -Is) memlm_15 D-4 form: $form" >> "$FL"
  [ -n "$FT1" ] && { mrun M1 F-T "$form" "$FT1" || return 1; }
  [ -n "$CONF_FZ" ] && { mrun M1 F-Z "$form" "$CONF_FZ" || return 1; }
  echo "$(date -Is) memlm_15 M1 done" >> "$FL"
}

lane_m2() {
  sleep 45                                     # M1 takes its slot first
  mrun M2 F-A hellinger "$CONF_FA" || return 1
  touch "$MARK/m2_fa.done"
  until [ -s "$OUTD/memlm/chosen_form_memlm.json" ] && [ "$OUTD/memlm/chosen_form_memlm.json" -nt "$MARK/m2_fa.done" ]; do
    sleep 60
  done
  local form
  form=$("$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['form'])" "$OUTD/memlm/chosen_form_memlm.json")
  [ -n "$FT2" ] && { mrun M2 F-T "$form" "$FT2" || return 1; }
  echo "$(date -Is) memlm_15 M2 done" >> "$FL"
}

lane_m1 &
lane_m2 &
wait
echo "$(date -Is) memlm_15 end" >> "$FL"
