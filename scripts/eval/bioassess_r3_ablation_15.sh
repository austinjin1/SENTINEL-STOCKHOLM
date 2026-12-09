#!/usr/bin/env bash
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
#
# The optional ablation `ma_zs_flat` of #7 on the UK design (amendment §5; dated entry of addendum_14), launched under
# addendum_15. `bioassess_r3_cpu_queue_14.sh` was never started: at registration GPUs 6-9 were held (Atlas 6-7,
# Pc-Q 8-9) with two Pc-Q folds waiting, and its lane G's timing run had no Pc-Q gate. G4 was then stamped, and
# `bioassess_r3_postg4_14.sh` covers that queue's CPU lanes (its F-Z step includes fz1, fz2 and fzb). The post-G4
# French GPU lanes come first (lead, 2026-12-08): this launcher is started only when cards are idle beyond them.
#   1. the 2-epoch timing run (worker `timing` of `bioassess_r3_ma_ablation_loop_15.sh`, behind its Pc-Q / free-card
#      gate), which fixes the chunk length by the §9.1 rule: floor(5,400 s / epoch seconds), at most 100;
#   2. two workers over the 19 UK areas (#7's split), each behind the same gate at every segment boundary.
# B2: nothing is scored or printed. 4 threads; segments of at most 45 minutes, killed at 115.
# Usage (detached by the caller with setsid nohup): bioassess_r3_ablation_15.sh <codepin_sha256>
set -u
SHA="$1"
REPO=/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM
PY=/home/bcheng/miniconda3/envs/sentinel2/bin/python
ALOOP="$REPO/scripts/eval/bioassess_r3_ma_ablation_loop_15.sh"
RUNS="${SENTINEL_RUNS:-/home/bcheng/STOCKHOLM/sentinel_runs}"
FL="$RUNS/bioassess/round3/fdev_r3/loop.log"
UL="$RUNS/bioassess/round3/ukdev_r3"
A="ANGLIAN - CENTRAL,ANGLIAN - NORTHERN,MIDLANDS - EAST,NORTH EAST - NORTH EAST,NORTH WEST - NORTH,SOUTH WEST - CORNWALL,SOUTH WEST - NORTH WESSEX,SOUTHERN - KENT & E. SUSSEX,THAMES - NORTH EAST,THAMES - WEST"
B="ANGLIAN - EASTERN,MIDLANDS - CENTRAL,MIDLANDS - WEST,NORTH EAST - YORKSHIRE,NORTH WEST - SOUTH,SOUTH WEST - DEVON,SOUTH WEST - SOUTH WESSEX,SOUTHERN - SOLENT & S. DOWNS,THAMES - SOUTH EAST"
mkdir -p "$UL" "$RUNS/bioassess/round3/fdev_r3"
cd "$REPO" || exit 1
echo "$(date -Is) ablation_15 start pid $$ codepin ${SHA:0:12}" >> "$FL"
bash "$ALOOP" timing "$SHA" ma_zs_flat "$A" 0 \
  || { echo "$(date -Is) ablation_15: timing run FAILED; report to the lead" >> "$FL"; exit 1; }
ep=$(sed -n 's/.*: 2 epochs, \([0-9.]*\) s\/epoch.*/\1/p' "$UL/timing_ma_zs_flat.log" | tail -n 1)
[ -n "$ep" ] || { echo "$(date -Is) ablation_15: no epoch time in the timing log; report to the lead" >> "$FL"; exit 1; }
chunk=$("$PY" -c "import sys; print(int(min(100, max(1, 5400 // float(sys.argv[1])))))" "$ep")   # §9.1 rule
echo "$(date -Is) ablation_15: ma_zs_flat $ep s/epoch, chunk_epochs $chunk" >> "$FL"
bash "$ALOOP" g_flat_a "$SHA" ma_zs_flat "$A" "$chunk" &
sleep 90
bash "$ALOOP" g_flat_b "$SHA" ma_zs_flat "$B" "$chunk" &
wait
echo "$(date -Is) ablation_15 end" >> "$FL"
