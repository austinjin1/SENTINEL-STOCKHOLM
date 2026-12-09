#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# The optional ablation `ma_zs_flat` of #7 on the 19-fold UK design (amendment §5; dated entry of addendum_14), seed 0.
# Addendum_15 copy of `bioassess_r3_ma_ablation_loop.sh` (addendum_14, never run), with a free-card gate and a timing
# mode; the addendum_14 file stays as pinned.
# A GPU job under the lead's instructions of 2026-12-08: GPUs 6 and 7 are free for it, and M6's stabilised Pc-Q re-run
# has priority on GPUs 6-9.
# * Each pass (segment) is one process through the GPU lock helper (sentinel.core.gpu, --min-free-mb 9000), on the
#   cards of SENTINEL_GPUS (default 6,7,8,9). It stops at an area or chunk boundary after MAX_MIN minutes (default 45;
#   exit 3) and is killed at 115 minutes. A fit resumes from its saved state.
# * Pc-Q priority (lead, 2026-12-08): before each pass, if a Pc-Q process of M6 that holds no GPU lock wants a card
#   of this list, the pass waits until that process holds a card or has ended. The next pass then takes any free card
#   of the list. A pass also starts only when a card of the list is free (addendum_15), so it never waits inside the
#   lock helper, where it could take a card before a Pc-Q process that arrives later.
# * Worker name `timing` (addendum_15): one 2-epoch timing pass of the recipe on the first area given, under the same
#   gate; it fixes the chunk length (§9.1) and makes no prediction.
# * Every python process has 4 threads (lead CPU rule).
# * B2: the fit prints no inner-validation number, and its pseudo-test predictions are never scored or tabled.
# Usage: bioassess_r3_ma_ablation_loop.sh <worker|timing> <codepin_sha256> <recipe> "<area>,<area>,..." <chunk_epochs>
set -u
W="$1"; SHA="$2"; RECIPE="$3"; AREAS="$4"; CHUNK="$5"
REPO=/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM
PY=/home/bcheng/miniconda3/envs/sentinel2/bin/python
S="$REPO/scripts/eval/bioassess_f_ukdev.py"
LOGDIR="${SENTINEL_RUNS:-/home/bcheng/STOCKHOLM/sentinel_runs}/bioassess/round3/ukdev_r3"
MAX_CHUNKS="${MAX_CHUNKS:-40}"
MAX_MIN="${MAX_MIN:-45}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export SENTINEL_GPUS="${SENTINEL_GPUS:-6,7,8,9}"
mkdir -p "$LOGDIR"
cd "$REPO" || exit 1

pcq_waiting() {   # exit 0 when an M6 Pc-Q python process holds no GPU lock and wants a card of SENTINEL_GPUS
  "$PY" -B - "$SENTINEL_GPUS" << 'EOF'
import os
import sys

from sentinel.core import gpu

mine = {int(g) for g in sys.argv[1].split(",") if g.strip().isdigit()}
held = " ".join(gpu.status().values()) + " "
for pid in filter(str.isdigit, os.listdir("/proc")):
    try:
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="ignore")
        env = open(f"/proc/{pid}/environ", "rb").read().decode(errors="ignore").split("\0")
    except OSError:
        continue
    if "hydromet_r3_loro_pcq" not in cmd or "python" not in cmd.split(" ", 1)[0]:
        continue
    if f"pid={pid} " in held:
        continue                                          # it holds a card already
    want = next((kv.split("=", 1)[1] for kv in env if kv.startswith("SENTINEL_GPUS=")), "")
    want = {int(g) for g in want.replace(" ", "").split(",") if g.isdigit()} or mine
    if want & mine:
        print(f"Pc-Q pid {pid} waits for a card of {sorted(want & mine)}")
        sys.exit(0)
sys.exit(1)
EOF
}

no_free_card() {  # exit 0 when no card of SENTINEL_GPUS is free (lock helper status)
  "$PY" -B - "$SENTINEL_GPUS" << 'EOF2'
import sys

from sentinel.core import gpu

mine = {int(g) for g in sys.argv[1].split(",") if g.strip().isdigit()}
st = gpu.status()
sys.exit(1 if any(str(st.get(g, "")).startswith("free") for g in mine) else 0)
EOF2
}

gate() {         # wait while a Pc-Q process waits for one of our cards, or while none of our cards is free
  local said=""
  while :; do
    if msg=$(pcq_waiting); then :; elif no_free_card; then msg="no card of $SENTINEL_GPUS is free"; else break; fi
    [ "$msg" != "$said" ] && { echo "$(date -Is) $W waits: $msg" >> "$LOGDIR/loop.log"; said="$msg"; }
    sleep 60
  done
  [ -n "$said" ] && echo "$(date -Is) $W resumes" >> "$LOGDIR/loop.log"
  return 0
}

if [ "$W" = "timing" ]; then
  gate
  echo "$(date -Is) timing $RECIPE start (2 epochs, area ${AREAS%%,*}) codepin ${SHA:0:12}" >> "$LOGDIR/loop.log"
  timeout -k 120 3600 "$PY" -B -m sentinel.core.gpu --name "m5_timing_${RECIPE}" --min-free-mb 9000 -- \
    "$PY" -B "$S" ma --recipe "$RECIPE" --time-only 2 --areas "${AREAS%%,*}" --threads 4 --codepin-sha "$SHA" \
    >> "$LOGDIR/timing_${RECIPE}.log" 2>&1
  rc=$?
  echo "$(date -Is) timing $RECIPE exit $rc" >> "$LOGDIR/loop.log"
  exit "$rc"
fi

echo "$(date -Is) $W start pid $$ recipe $RECIPE chunk_epochs $CHUNK max_min $MAX_MIN gpus $SENTINEL_GPUS codepin ${SHA:0:12} areas $AREAS" >> "$LOGDIR/loop.log"
for i in $(seq 1 "$MAX_CHUNKS"); do
  gate                                                  # Pc-Q first; start only on a free card
  echo "$(date -Is) $W pass $i start" >> "$LOGDIR/loop.log"
  timeout -k 120 $(( 115 * 60 )) "$PY" -B -m sentinel.core.gpu --name "m5_${RECIPE}_${W}" --min-free-mb 9000 -- \
    "$PY" -B "$S" ma --recipe "$RECIPE" --areas "$AREAS" --chunk-epochs "$CHUNK" --threads 4 --max-minutes "$MAX_MIN" \
    --codepin-sha "$SHA" >> "$LOGDIR/$W.log" 2>&1
  rc=$?
  echo "$(date -Is) $W pass $i exit $rc" >> "$LOGDIR/loop.log"
  [ "$rc" -eq 0 ] && { echo "$(date -Is) $W done" >> "$LOGDIR/loop.log"; exit 0; }
  [ "$rc" -ne 3 ] && { echo "$(date -Is) $W stopped on exit $rc; report to the lead" >> "$LOGDIR/loop.log"; exit "$rc"; }
done
echo "$(date -Is) $W MAX_CHUNKS reached; report to the lead" >> "$LOGDIR/loop.log"
exit 5
