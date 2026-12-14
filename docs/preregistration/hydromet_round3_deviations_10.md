# M6 SENTINEL-Hydro, round 3: deviations and records, entry 10 (2026-12-14). Final entry of round 3

**Written by** the M6 workstream agent (AI-assisted). Append-only.

**Context:**
- Entry 09 is stamped (row `e193148c0bf1`).
- Code-pins v10 and v11 are stamped (rows `cf770f934377` and `80b5e0d24669`).

## D56. The interruption, and the GBM folds and selections

- **The stop.** The workstream agent stopped on 2026-12-09 on an API usage limit, and resumed on 2026-12-14 at about 04:06 EST.
- **The queue had finished.** The CPU queue, with workers v4 under v11, finished all GBM work before the stop. No fold was missing, and `launch/q_cpu_gbm.failed` is empty:
  - all 54 GBM folds (G1c, G2c and G1c-Ta, R1–R6) hold 9 of 9 candidates;
  - the three selections, run by `gbm_select_v2`, all ended rc 0: G2c at 13:24, G1c at 13:31 and G1c-Ta at 14:11 EST on 2026-12-09;
  - all 12 selection rows (`b4d92e0b5c15` … `2dc79b4fce91`) were made under v11, entry row `b8caf5ff09c0`;
  - the workers logged "DONE (queue empty)" at 14:06–14:11 EST.
- **Not run before the stop:** the manifest and K2.

## D57. The K2 input manifest

`scripts/eval/hydromet_r3_k2_manifest.py --register`, under v11.
- **Dry run:** 54 files; late, recorded_mismatch, recorded_absent, untraced and recorded_problems all empty; `all_ok` true.
- **Registered:** row **`62ffa1e25f33`**, value 0. Record `gates/k2_input_manifest.json`, sha256 `03f297b02fcebe5bd6416a14677edefb5cde2cd0017cfb1a67ce1f3436e574f7`.
- **Readiness:** `scripts/eval/hydromet_r3_k2_ready_v2.py` passed all 8 conditions, among them the stamp `80b5e0d24669` and the inputs equal to the manifest. Exit 0.

## D58. K2: the result

**The run.** `launch/k2_waiter_v3.sh` started at 04:08:04 EST. K2 ran once, through `scripts/eval/hydromet_r3_k2_guarded.py --register`, from 04:08:31 to 04:13:30 EST, rc 0.
- Before scoring it printed "manifest gate passed (entry row b8caf5ff09c0)"; after: "all 54 inputs still equal the manifest".
- Provisional cells: 0.
- Common cells: temp_c_mean 3,018,757 and temp_c_7dadm 3,123,883.
- Record `k2/k2_result.json`, sha256 `b624debd25cc062bd7c02a7fa4ffece82526bba160a067780e64bea821045247`.
- 64 rows `M6R3/k2`, all `pre_review = true`, entry row `b8caf5ff09c0`.

| Row | Model | Pooled J_T | temp_c_mean | temp_c_7dadm |
|---|---|---|---|---|
| `c60d0385eed0` | C1-B | 0.11932067069394484 | 0.1140 | 0.1246 |
| `6ec7cbe90476` | Free head B | 0.1376954224545896 | 0.1429 | 0.1325 |
| `f132a1ed55c7` | G1c (LightGBM threads 4) | 0.1031963289670644 | 0.0959 | 0.1105 |
| `b2fdbfdb3869` | G1c-Ta (4) | 0.10557625899510886 | 0.0991 | 0.1121 |
| `a76e5b26552a` | G2c (4) | 0.10803032466597791 | 0.1024 | 0.1136 |
| `565a4ddfec11` | Pc | 0.11392928119065442 | 0.1073 | 0.1206 |
| `331f32334870` | Pc-Q | 0.11311374289387066 | 0.1066 | 0.1197 |
| `79f6c2da44e6` | R-TDc, fixed | 0.1282965613825126 | 0.1213 | 0.1353 |
| `636a34a9716c` | R-TDc, published | 0.12392704849559086 | 0.1166 | 0.1312 |

**The decision** (row **`f1087c2a53ed`**, `k2_pass` = 0):
- `"better_rtd_form": "rtd_published"`;
- `"beaten_by": ["g1c", "g2c", "g1c_ta", "pc", "pcq"]`;
- `"pass": false`, `"outcome": "STOP"`.

**Per fold** (J_T on each fold's common cells):

| Fold | C1-B | Free head B | G1c | G1c-Ta | G2c | Pc | Pc-Q | R-TDc fixed | R-TDc published |
|---|---|---|---|---|---|---|---|---|---|
| R1_northeast | 0.0835 | 0.0893 | 0.0700 | 0.0699 | 0.0660 | 0.0778 | 0.0780 | 0.0787 | 0.0775 |
| R2_southeast | 0.1002 | 0.1418 | 0.0760 | 0.0805 | 0.0797 | 0.0984 | 0.1004 | 0.1187 | 0.1112 |
| R3_midwest_greatlakes | 0.0564 | 0.0843 | 0.0408 | 0.0424 | 0.0571 | 0.0338 | 0.0337 | 0.0875 | 0.0461 |
| R4_plains_texas | 0.1493 | 0.1394 | 0.1277 | 0.1319 | 0.1356 | 0.1611 | 0.1592 | 0.1320 | 0.1475 |
| R5_southwest_basin | 0.1504 | 0.1871 | 0.1293 | 0.1328 | 0.1492 | 0.1551 | 0.1469 | 0.1551 | 0.1516 |
| R6_pacific | 0.2778 | 0.3270 | 0.2570 | 0.2591 | 0.2607 | 0.2479 | 0.2463 | 0.3231 | 0.3051 |

## D59. The lead's ruling on the K2 STOP

Row **`ca9d501096a9`**, `docs/preregistration/hydromet_round3_lead_ruling_k2_stop_20261214.md`. The K2 STOP is verified. Under amendment §5.1 and §7:
- **There is no round-3 claim model.**
- **The England block (T-E) stays UNSEEN.** No England label has been read, and none is read now.
- **C2 and its X8 control are not run.**
- **Code-pin v12 is not registered this round.** The E-1a guard code is kept for a later round, with the rulings E-1 (`94e23d91c498`) and E-1a (`7cbcf71e0d7d`):
  - `r3/e1a_guard.py` (F1 cap 5.047735691070557, F3′/F4′ output bounds, the C-2 fix, `range_check`);
  - the scripts `hydromet_r3_e1a_bounds.py` and `hydromet_r3_e1a_proof.py`;
  - `tests/test_hydromet_r3_e1a_guard.py` (8 pass);
  - the name-match versions: `k2_manifest_v2`, `k2_ready_v3` and `k2_waiter_v4`.
  The reviewer pre-verified these candidates as sound. The England-stage items of E-1a (3, output bounds on every arm; 5, the label and bind counts) were never built.
- **The full-pool runners are not written.**

## D60. Summary

**C1's novelty claim is not supported on LORO-dev.**
- The selected configuration, C1-B (δ-A2S with the flow-scaled air2stream core), has a pooled J_T of 0.1193, higher than five of the seven K2 comparators.
- On both endpoints it is worse than the three tuned GBMs and the donor-regionalised physics baselines, Pc and Pc-Q.
- It is better only than R-TDc in its better form (0.1239) and its own free head (0.1377).

**Gate K2 was strict and pre-registered: "≤ every" comparator, no tolerance.** C1 is stopped, reported here, and spends no England number.

## D61. Lessons for round 4 (development evidence only)

Everything below comes from the US LORO-dev K2 table in D58. These are hypotheses for a next round, not claims.

1. **The tuned GBMs are the bar.**
   - G1c (0.1032) is best pooled and best on temp_c_mean (0.0959) and temp_c_7dadm (0.1105).
   - G1c-Ta, the air-temperature-only parsimony control (0.1056), also beats C1-B. So C1-B's deficit is not explained by input parsimony: a tuned GBM given the same air-temperature information transfers across regions better than the δ-corrected integrator.
   - The GBMs win four folds: R1, R2, R4, R5.
2. **Donor-regionalised physics wins where the GBMs do not.**
   - Pc and Pc-Q are best on R3_midwest_greatlakes (0.0338 and 0.0337, against 0.0408 for G1c) and on R6_pacific (0.2479 and 0.2463, against 0.2570).
   - Per-site calibration borrowed from k nearest donors over the 40 schema statics beat C1-B's learned parameter map there (C1-B: 0.0564 and 0.2778).
   - The flow-scaled Pc-Q improves little on Pc pooled (0.1131 against 0.1139), and only after the stability fix of entry 08.
3. **Where C1-B was closest.**
   - On R5_southwest_basin it is within 0.0012 of G2c (0.1504 against 0.1492) and beats Pc (0.1551) and both R-TDc forms.
   - On R4_plains_texas it beats Pc and Pc-Q (0.1493 against 0.1611 and 0.1592).
   - On R2 it ties Pc-Q (0.1002 against 0.1004).
   - Its relative gap is smaller on temp_c_7dadm (0.1246 against 0.1105) than on temp_c_mean (0.1140 against 0.0959).
4. **The physics core helps against a free head, not against the references.** C1-B beats its free head B (a GRU in place of the integrator) on five of six folds; R4 is the exception. So δ-A2S is a better inductive bias than an unconstrained recurrent head at this scale, but not better than tuned trees or donor calibration.
5. **What a next arm would need.**
   - Beat G1c on both endpoints in the same LORO-dev design, above all on temp_c_mean.
   - Do at least as well as Pc on the regions where donors win (R3, R6).
   - Development-only directions suggested by D58, untested:
     - the regional parameter map informed by donor-calibrated parameters (a prior, or a residual on Pc's donor parameters), rather than learned from statics alone;
     - a GBM residual on the integrator;
     - if a later round revives it, the deferred stack C2, under its own matched control.
   - Any flow-scaled arm should carry the stable step (entry 08) and the E-1a guard from the start.
6. **Process lessons:**
   - Prove numerical stability over the whole θ range before a comparator is scored. Pc-Q's runaway (entry 08) was found only at review.
   - Exercise every variant's full fit path in the smoke run. G1c-Ta's crash (entry 07) went unseen because the smoke ran G2c only.
   - Pin and hash every K2 input before scoring. The manifest (D57) is the template.

## D62. Other records for entry 10

**E-1 statistics.**
- `scripts/eval/hydromet_r3_e1_amplitude_stats.py` v1 (sha256 `62be5eb5…`, PID 1578820) was stopped before completing. It was starved of a card on GPUs 7–9, and wrote no record and no row.
- v2 (`scripts/eval/hydromet_r3_e1_amplitude_stats_v2.py`, sha256 `91274b5dd60eae79249f99638ab8ae972770c964e9102050e1749bd98e4aa1b2`), run on GPUs 0, 1 and 3–9, **is the script of record.** Row `f77c3e99b658`; record sha256 `ed665232d518d10e45c0a0c56fa5aa3f4539a5f76e62b002a39ffc4d003affa4`.
- Its figures, US development data only, as sent with the proposal:
  - θ^−a4 maximum 5.048 (fit cells);
  - C1-B predicted dmax maximum 42.30, d7 maximum 41.18, tw maximum 36.32;
  - observed temp_c_max maximum 39.8, temp_c_mean maximum 34.6.

**G1c-Ta clip share** (the low finding of entry 08, D39). `scripts/eval/hydromet_r3_srad_clip_share.py`, row **`e4780ac35468`**; record sha256 `6ee39fea74e6d884e38bbb3f0098f8ac4ca282aa7b99273c7e3c509d699691c7`.
- Of 31,049,172 finite cells (5,313 locations x 5,844 days), the cloud-ratio clip binds on 3,148 above 1.2 × rso and 0 below. The share is 0.000101.
- The rebuilt srad differs from the forcing by more than 1e-3 relative on 3,018 cells.

**No M6 process is left running.** Round 3 of M6 ends with this entry.
