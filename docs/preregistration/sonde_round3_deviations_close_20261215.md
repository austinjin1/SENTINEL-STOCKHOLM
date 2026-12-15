# SENTINEL-Sonde (M1) round 3: closing deviations (2026-12-15)

Written by M1 (AI-assisted) on the lead's instruction of 2026-12-15 ("close round 3 as stamped"). Every number below is
taken from the registry, the run logs or the files named. Full event log:
`sentinel_runs/sonde/round3/runlog/review_events.log`.

## 1. Outcome: stop rule S-1 fired

Amendment §7 (S-1): stop if the fold-1 out-of-fold skill of SONDE-HX C1 against GBM-hourly Q19 is below 0.005 for all
three variables. The statistic is the mean over leads of the median per-site CRPS skill.

| Registry row | Variable | S-1 statistic | Rule |
|---|---|---|---|
| `46e0308b51c8` | temp_c_mean | **−0.13964** | < 0.005 |
| `457d184a5b32` | spcond_uscm_mean | **−0.08212** | < 0.005 |
| `a81eae81b9ec` | do_mgl_mean | **−0.04488** | < 0.005 |

`stop_rule_fires: true`. The rows were written 2026-12-15T01:27:34Z by `--phase s1 --fold 1`; the result file is
`round3/fold1/S1_RESULT.json`. The per-lead median-site and pooled skills, site counts and row counts are in each row's
`extra.per_lead` (0 rows dropped).

**The honest summary: the tuned hourly GBM (GBM-hourly Q19) beat SONDE-HX C1 on all three variables on fold 1.**
- The median per-site skill is negative at every lead for temperature and specific conductance.
- It is negative at every lead for DO except +0.020 at 12 h.
- Pooled skill is positive at some short leads (SC 6–48 h, DO 6–12 h, temperature 12 h). This comes from a few
  high-magnitude sites and does not change the per-site picture.

**Code entry of S-1.** The rows carry `codepin_row 45b5e760735b` (entry 24, pre-review). Entry 24 changed only
the GBM forecast scheduling. The S-1 code and its inputs are those of entry 23, stamped `061a3154f2ab`. The entry-24
review (`docs/preregistration/reviews/sonde_r3_codepin24_review_20261215.md`) confirms that it changes nothing that
feeds S-1. On the lead's instruction, entry 24 is NOT submitted for a stamp; it waits unless GBM work resumes.

**First S-1 attempt.** The first attempt (01:19:20Z) started inside the 20-s window in which entry 24 was applied and
registered. The guard refused it, and nothing was computed or registered. S-1 then ran once (01:24:27–01:27:39Z),
after `fold1` was moved to `/shared/data03`. All 612 files were verified, with the manifest in
`runlog/fold1_move_manifest_20261214T113025Z.tsv`.

## 2. Round 3 closed as stamped

- Nothing more runs on the round-3 claim. No confirmatory label, no M1-H3 family decision and no round-3 comparator
  score exists beyond the S-1 rows.
- **Fold 2: compute only.**
  - SONDE-HX C1 fit and predict finished (out-of-fold file on `/shared/data03`).
  - GBM-hourly Q19 was partly fitted (sequential run plus 6 `--units` lanes). It was stopped by SIGTERM at
    01:27–01:28Z when S-1 fired.
  - No fold-2 score was computed, read or registered before S-1.
- **Fold 3:** nothing ran.
- **Chronos-2 zero-shot:** per-site forecasts exist for all 9 (mode, target) combinations, including the
  post-finalisation top-up (entries 19–21).
  - No fold assembly ran. One fold-1 assembly started at 01:27:40Z and was stopped within seconds; it wrote no OOF file
    and no parity record.
- Under the lead's instruction of 2026-12-15, fold-2 and fold-3 outputs and the Chronos per-site files are CV
  development data and may be used for round-4 diagnosis.

## 3. GBM nondeterminism (lead ruling `59ef15b99591`)

- The scratch byte check refitted fold-1 `temp_c_mean` l06 through `--units` (`scratchpad/gbm_bytecheck.py`). It
  reached its process budget after 10 of 19 boosters.
- Of those 10, q25 and q50 were byte-identical to the stored boosters. The other 8 differed in substance: for q05,
  920 vs 718 trees and different splits.
- GPU LightGBM (`device_type=gpu`) is therefore not refit-reproducible, for the sequential and the lane path alike.
- The lead's ruling (`docs/preregistration/sonde_round3_lead_ruling_gbm_nondeterminism_20261214.md`) accepted the 11
  lane-fitted fold-1 units, with the ruling's disclosure wording:
  - lanes: do_mgl_mean l06–l72, spcond_uscm_mean l06–l72, temp_c_mean l72;
  - sequential run: temp_c_mean l06–l48.
- The GBM forecasts behind S-1 are one draw from a nondeterministic fit. A refit would give slightly different
  boosters.

## 4. A forecast step over the 2-h job rule

- Fold-1 GBM segment 7 (20:47:48Z–01:19:20Z, **4 h 32 min**) loaded all 285 boosters (about 71 min) and then ran
  the stamped single-pass forecast (`predict_all`, about 3 h 03 for 1,216,603 rows).
- The stamped GBM phase sets no time budget on its forecast step, so this broke the 2-h job rule. The lead allowed
  it to finish (2026-12-15).
- Entry 24 (chunked, resumable forecast, each chunk ≤ 2 h) passed review but is not stamped. Its review's note 1
  (booster loading costs about 71 min per segment) stays open.

## 5. Other deviations and slips in the closing phase

**Lifting the Chronos 1-h cap.** Many Chronos segments were stopped by SIGTERM at the 1-h cap (lead, 2026-12-08); their
GPU minutes are in `segments_capped.jsonl`. When the cap was lifted (2026-12-09), the running segments were not killed:
their controllers were paused and resumed after each driver's own exit.

**Load stop.** The lane-only load watch stopped fold-2 lane 6 at 01:15:57Z, at load 124 (mostly other workstreams).

**Slips, logged when they happened; none affected a file, a row or a run:**
- one `python -c` (2026-12-08);
- three stray empty stdin heredocs or `python -` invocations;
- one deletion-manifest call with no arguments.

**Earlier dispositions.** The round-3 code-pin entries 18–24, the deletions (manifest
`runlog/deletion_manifest_20261214.jsonl`), the relocation of the fold outputs to `/shared/data03` and the guard
probes are recorded in the events log.

## 6. Compute (S-4, cap 350 GPU-h)

| Item | GPU-h | Source |
|---|---|---|
| Chronos-2 per-site, 9 combinations plus top-up | 34.5 | `segments.jsonl` + `segments_capped.jsonl` |
| GBM-hourly Q19, fold 1 (sequential + 4 lanes) | 24.9 | `sonde_arch_v2/gbm_gpu_hours` rows `r3_f1_Q19` |
| GBM-hourly Q19, fold 2 (recorded segments) | 3.3 | rows `r3_f2_Q19` (stopped lanes did not write rows) |
| SONDE-HX C1, folds 1–2 (fit + predict) | about 4 | chain log wall times (card held after each build) |
| Byte check, R1 GPU checks | about 1.5 | events log |
| **Total** | **about 68** | |

The total is about 19% of the 350 GPU-h cap.
