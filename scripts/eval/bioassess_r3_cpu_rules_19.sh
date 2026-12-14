# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# M5's CPU rules for its round-3 launchers (addendum_19), sourced by `bioassess_r3_memlm_units_19.sh` and
# `bioassess_r3_postg4_cpu_19.sh`. Scheduling only.
# * M5's own budget (lead rule): at most 3 M5 CPU workers while the 1-minute load is below 60, at most 2 from 60 to 80,
#   and no new pass above 80. The workers counted: the UK / French loops, the python steps of the launchers, a refs
#   pass whose loop has gone (review D1), MEMLM passes of earlier launchers, and the passes of this entry's BASE MEMLM
#   lanes (live markers). The passes of EXTRA MEMLM lanes are not M5's budget: the lead allocates them.
# * Extra MEMLM lanes (lead, 2026-12-08): a lane starts only below load 60 and stops above 80, at a pass boundary.
# Tests set LOADAVG_FILE to a file of their own.
: "${PY:=/home/bcheng/miniconda3/envs/sentinel2/bin/python}"
: "${LOADAVG_FILE:=/proc/loadavg}"
: "${POLL:=60}"
LOAD_START=60          # a pass (base or extra) starts only below this ...
LOAD_STOP=80           # ... and none starts above this; a lane above it at a pass boundary stops until below 60
SLOTS_LOW=3            # M5's CPU workers while the load is below 60 ...
SLOTS_HIGH=2           # ... and from 60 to 80

load1() { cut -d' ' -f1 "$LOADAVG_FILE"; }

base_markers_live() {  # $1: the MEMLM lanes' marker folder: live base-lane passes (pid in the marker still running)
  local n=0 f pid
  for f in "$1"/active_base_*; do
    [ -e "$f" ] || continue
    pid=$(cat "$f" 2> /dev/null)
    [ -n "$pid" ] && kill -0 "$pid" 2> /dev/null && [ "$(awk '{print $3}' "/proc/$pid/stat" 2> /dev/null)" != Z ] \
      && n=$((n + 1))
  done
  echo "$n"
}

n_cpu() {              # $1: the MEMLM lanes' marker folder; $2: this entry's code pin (its MEMLM passes are counted
  local a b c d e      # by marker, base lanes only)
  a=$(pgrep -fc '^bash [^ ]*bioassess_r3_(ukdev|fdev)_loop\.sh ')
  b=$(pgrep -fc "^$PY -B [^ ]*(bioassess_f_extract_chemistry\.py|bioassess_f_chunk_plan\.py|bioassess_f_fdev\.py (design|table|variant-plan|region-offset))")
  c=$(ps -eo ppid=,args= | awk '$1 == 1 && $2 == "timeout" && /bioassess_f_(ukdev|fdev)\.py refs/' | wc -l)
  d=$(pgrep -af "^$PY -B [^ ]*bioassess_f_memlm_fdev\.py (run|choose-form)" | grep -vc -- "--codepin-sha $2")
  e=$(base_markers_live "$1")
  echo $(( a + b + c + d + e ))
}

slot_ok() {            # $1 load, $2 workers: M5's budget
  awk -v l="$1" -v n="$2" -v s="$LOAD_START" -v t="$LOAD_STOP" -v lo="$SLOTS_LOW" -v hi="$SLOTS_HIGH" \
    'BEGIN { exit !((l < s && n < lo) || (l >= s && l <= t && n < hi)) }'
}

wait_slot() {          # $1 marker folder, $2 code pin, $3 slot lock: one waiter at a time, held 30 s after a slot
  exec 9>"$3"          # is found so that the new worker is counted
  flock 9
  until slot_ok "$(load1)" "$(n_cpu "$1" "$2")"; do sleep "$POLL"; done
  ( sleep 30; flock -u 9 ) &
  exec 9>&-
}

below_start() { awk -v l="$(load1)" -v s="$LOAD_START" 'BEGIN { exit !(l < s) }'; }
above_stop() { awk -v l="$(load1)" -v t="$LOAD_STOP" 'BEGIN { exit !(l > t) }'; }
wait_start() { until below_start; do sleep "$POLL"; done; }      # an extra lane's start rule
