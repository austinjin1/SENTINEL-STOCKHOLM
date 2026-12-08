# M2 SENTINEL-Orbit (code key `orbit`): round-3 plan — phase 1, review and proposal

**Date:** 2026-12-07. **Author:** M2 workstream agent, for the lead. AI-assisted.
**What this is:** a phase-1 plan under `docs/plans/round3/ROUND3_BRIEF.md`. It is a proposal, not a pre-registration,
not a result and not an edit to any protocol.
**What was done to write it:** no model was fitted, no validation metric was computed on any arm, nothing was written to
the registry, nothing was downloaded, and no existing file was edited. The only reads of protected data were key and
count columns (site, date, coordinates, chip metadata, per-target `*_n_same_day` counts); no label value of a
reserved or unseen block was read. The read-only scripts are listed in Appendix A.

**Evidence conventions.** Every number has a registry id or a file path. Validation numbers are dev_v5, cell
`valxval_lake` unless stated, paired role-block bootstrap (B = 2,000), negative difference = SENTINEL better. They are
development numbers, never claims. Literature tags:
- **[V]**: the page, abstract or PDF was opened this session by my one literature helper (WebSearch/WebFetch);
- **[U]**: seen only in a search snippet or a secondary source; unverified.

I did not open any of the papers myself.

---

## 0. Summary for the lead

- **Status.** No M2 test look has ever been taken and no label exists. v1 (SatWQ-Net `satwq_v5_noaug_ssl3`) is
  level with MDN_B on validation chl-a (−3.96 [−8.94, +0.94]) but passes the §15.1 shape on validation **Secchi**
  against both MDN_B and the GBM, in all 5 seeds. The v1 freeze is blocked by governance items (W8, plus one new
  finding), not by science.
- **Pending headline v1 look: take it; it is not moot.** It is queued and pre-registered, and dropping it after seeing
  validation would be an outcome-dependent choice. Its H2 Secchi endpoint has power about 0.74. The v1 freeze is also
  the gate for every round-v2 arm (R-19).
  - **One sequencing condition:** stamp the round-3 addendum **before** the M2/test claim. R-22 bars any arm stamped
    after that claim from the Test-S v2 selection.
  - This costs the look nothing: the pre-look fixes take one to two days anyway.
- **Top proposal: SatWQ-Atlas.** One wavelength-token model trained across six sensors (S2A/B, L5/7/8/9) and two
  atmospheric-correction (AC) processors (Sen2Cor and ACOLITE-DSF).
  - It adds a lake-history set encoder over each water body's multi-decade matchup spectra.
  - It is built from AquaCorr-Global v1.0, which is **already on disk** (1,984,387 matchups, CC BY 4.0): no download
    and no new imagery.
  - ACOLITE window statistics exist for about 60% of dev WQP rows (31,799 of 53,136 within 100 m on the same date,
    before AquaCorr's own QC, which passes 60.6% of its S2 rows).
  - In the 2026-12-07 sweep (§4.3), multi-date set context was **not found**. A joint cross-sensor model with
    SRF-aware tokens and multi-processor AC inputs were each only **partly** found: related work exists, none of it
    tested on unseen lakes. No work combines the three.
- **Test blocks.**
  - **Test-S** (reserved 2026-11-10, unspent), entered through the stamped v2 selection. MDE80 from registered SEs:
    chl-a 5.7–6.8 MdSA points against MDN_B (Holm α 0.025); Secchi 4.2–5.0 (α 0.0083).
  - **Test-L** (new, defined now from counts): AquaCorr Landsat matchups at test-role US lakes, 1984–2023, never loaded
    by any model.
    - All Landsat ≤ 2023: chl-a 13,678 rows / 1,310 water bodies / 249 blocks; Secchi 30,154 / 1,420 / 230.
    - Estimated MDE80 vs MDN_B (Holm α 0.025): chl-a 5.3, Secchi 3.6.
  - A European block is **not viable**: AquaCorr Europe holds only 70 QC-passed in-lake chl-a rows in test-role lakes
    (7 blocks).
- **P(label).**
  - P(≥ 1 scoped M2 label this round) ≈ 0.45–0.55. Test-S Secchi carried by v1, A0 or v2 is the largest part, at
    ≈ 0.35.
  - P(≥ 1 label attributable to Atlas) ≈ 0.20–0.25.
  - P(any chl-a label) ≈ 0.10–0.20.
  - All of these are held down by R-10's binding comparator, the MDN_B + GBM average. On dev_v4 validation v1 led it
    by only about 2.5 points on Secchi and 1.4 on chl-a.
- **Compute.**
  - Pending round-v2 arms: A0 3 GPU-h, A1 about 16 GPU-h.
  - Atlas: about 25–30 GPU-h and about 55–80 CPU-h (thread-hours, as the registry's `cpu_hours`); wall clock about
    8–10 days after the stamp.
- **Blockers, all lead-side** (§8). The first three gate the v1 look:
  1. a ruling on the unruled R-07/R-08/B-02 scorer changes;
  2. the re-review of candidate `5a900f3e…`;
  3. the v1 import-closure gap I found (§3.1);
  4. reserving Test-L before any result;
  5. the R-9b and R-25 scope rulings, needed only for the rank-3 arm (Archive-SSL).

---

## 1. Where the model stands

### 1.1 Test looks and labels

| Look | Block | State | Registry |
|---|---|---|---|
| `M2/test` (v1 headline) | test-role lakes × 2024–25; Test-B 2026; pooled | **not taken**. No `FREEZE_orbit.json`; the look folder is empty. The stray `ABORTED.json` was moved to `sentinel_runs/orbit/stray_markers_removed/` (R-24) | no claim, seal or score row |
| `M2U/test` (Track U) | held-out regions × test years | **not taken** | none |
| `M2S/test` (Test-S, v1 + v2) | test-role lakes × 2015–2023 | **not taken**; reserved 2026-11-10 | none |

**Labels so far: none.** The 11-24 review confirms that "Orbit has no test look"
(`REVIEW_REPORT_CODEBASE_2026-11-24.md` l.397).

### 1.2 Best validation numbers on live tracks, against the bar

Selected v1 = `satwq_v5_noaug_ssl3` (selection row `cd8afa764afb`, which supersedes `6e7d3d36dcd6`; ruling of record
in lead rulings 03 §1). The comparators are the dev_v5 families, val-selected.

| Target (cell, n) | v1 MdSA | vs MDN_B [val-sel] | vs GBM-imagery-context [val-sel] | Seeds | §15.1 shape on val |
|---|---|---|---|---|---|
| chl-a (`valxval_lake`, 1,374) | 48.533 (`cbe87b81a473`) | −3.957 [−8.944, +0.942], p 0.115 (`903323f1393c`) | −8.125 [−16.373, −0.181], p 0.048 (`f5ba3ae6e275`) | **2 of 5** beat MDN_B | **not met** |
| Secchi (`valxval_lake`, 2,311) | 23.619 (`1a8fa8a16dd6`) | −5.586 [−8.561, −2.944] (`cc08ac3c62c0`) | −5.773 [−8.652, −2.856] (`719ee1b31ec4`) | 5 of 5 vs both | met on val (development only) |
| TSS (`valxval_lake`, 537) | 46.372 (`375f9971d81b`) | −12.475 [−16.650, −2.381], p 0.018 (`011b71c5b8d3`) | −10.727 [−18.195, +4.949], p 0.241 (`bc98b75410b9`) | — | not met (GBM) |
| Turbidity | descriptive under R-18 (headline MDE80 33.7, `cc0b58e51f41`) | | | | — |
| Events, E4a t12 | derived AUPRC 0.8612; ΔBrier vs MDN_B P −0.0094 [−0.0216, +0.0008] (`fb7474432753`) | | | | not met; the derived route is indistinguishable from the direct head |

Other reference points:
- Incumbent `satwq_v5_noaug`: chl-a 48.565 (`f7b6a622ef1c`), vs MDN_B −3.925 [−9.075, +0.803] (`4eebef69b975`), with
  4 of 5 seeds better.
- ssl3 with context off: chl-a 48.355 (`00fd8855ade5`).
- MDN_B[val-sel] 52.49.
- The 11-24 reviewer's paired difference, ssl3 − incumbent: −0.032 [−2.89, +3.30].

### 1.3 Configurations counted

- `configs_tried.jsonl` holds 97 configuration hashes over all models and data versions; that is the figure in
  `cd8afa764afb`.
- 14 SatWQ configurations (7 plain, 7 +GBM) were scored on dev_v5 validation, and 21 across all versions (review W2d).
- Every claim must state both numbers with these definitions.

### 1.4 Spent blocks

**None.** M2 has never scored a test row.

### 1.5 Reserved unseen blocks still available: counts and power (counts only)

Sources:
- `orbit_split_report_dev_v5.json` `protected_cell_counts`;
- `sentinel_runs/orbit/cache/dev_v5m/info.json` `m7_c1`;
- my keys-only AquaCorr inventory (Appendix A, script 5).

Power method:
- Start from the **registered** test-SE rows of `orbit_power_dev_v5`. The only plain-family rows are those of
  `compare_satwq_v5_noaug+gbm`: chl-a vs MDN_B SE 2.98 at 84 blocks (`2129219010a0`); chl-a vs GBM 2.442
  (`84fcbd0e3f06`); Secchi vs MDN_B 1.845 at 92 blocks (`4ffc45a98dfa`); Secchi vs GBM 1.018 (`4b9bdaf0daef`); TSS vs
  MDN_B 3.80 at 53 blocks (`57b56a16aa45`).
- Scale each SE by √(B_registered / B). This is the protocol §5a / R-16 block-resampling SE.
- MDE80 = (z₁₋α/₂ + 0.84) × SE at the family's smallest Holm α.

These are design estimates. The binding numbers are `orbit_power_S_dev_v5m` (R-16), not yet computed.

| Block | State | Rows / water bodies / role blocks (chl-a; Secchi) | MDE80 vs MDN_B; vs GBM | Power at the v1 val effect |
|---|---|---|---|---|
| Headline `testxtest_lake` 2024–25 (`M2/test`) | queued | chl-a 615 / 209 / 84; Secchi 1,442 / 394 / 92; TSS 166 / 73 / 53; turbidity 420 / 86 / 50 | chl-a 8.34 (α 0.05, `1037da093af5`). Secchi vs MDN_B 5.17 at α 0.05 (`83d2717e2329`), 5.97 at the H2 Holm α 0.0167; vs GBM 2.85 at α 0.05 (`2299c7e34d4f`) | chl-a 0.26 (and the per-seed rule fails on val); Secchi 0.74 vs MDN_B, ≈ 1.0 vs GBM |
| Test-B 2026 (`testxtest_b_lake`, in `M2/test`) | queued | chl-a 22 / 11 / 8; Secchi 151 / 70 / 20 | descriptive | — |
| **Test-S** `testxarchive_lake` (reserved 2026-11-10) | unspent | chl-a 2,677 (1,989 ≤ 2021 + 688 in 2022–23); water bodies ≤ 748; blocks 154–217. Secchi 6,587 (4,850 + 1,737); blocks 153–217. TSS 749; turbidity 1,320 (NTU + FNU). All targets: 11,350 key rows, 993 water bodies, 217 blocks after the M7 C-1 removal (49 rows) | chl-a 6.8 / 6.2 / 5.7 at B = 154 / 185 / 217 (Holm α 0.025); vs GBM 5.6–4.7. Secchi 5.0–4.2 (α 0.0083); vs GBM 2.8–2.3. TSS 9.4–7.5 (MDN_B), 12.0–9.6 (GBM): confirmatory under R-18. Turbidity 30–24: descriptive | chl-a v1 0.39 (0.19 after 30% shrinkage), with v1's per-seed rule failing on val. Secchi v1 0.95 (0.64 shrunk) vs MDN_B, ≈ 1.0 vs GBM. At v1 + 2 points on chl-a: 0.77; at + 3: 0.89 |
| Track N on Test-S (TP, TN, DOC) | unspent; binding counts not yet written | upper bounds before scene match and QC: TP 29,518 site-dates / 276 blocks; TN 8,724 / 182; DOC 2,304 / 165 (amendment §2.6) | MDE rule of §2.6 (> 15 → descriptive), computed later | — |
| Test-C (prospective WQP, Oct 2026 – Sep 2027) | future | — | — | outside the paper's window |
| **Test-L (proposed new, §7.1)** | AquaCorr Landsat QC-passed, in-lake, non-buffer rows of test-role US water bodies ≤ 2023; never loaded by any model | L8/9 2013–23: chl-a 3,832 / 647 / 151; Secchi 4,342 / 616 / 122; TSS 471 / 124 / 69. L5/7 1984–2012: chl-a 7,715 / 1,042 / 211; Secchi 23,253 / 1,279 / 205 | all Landsat (union): chl-a 13,678 / 1,310 / 249, Secchi 30,154 / 1,420 / 230; MDE80 chl-a 5.3, Secchi 3.6 (Holm α 0.025, scaled from the S2 SEs) | no Landsat val number exists |
| Europe (AquaCorr; considered) | **not viable** | test-role ≤ 2023 in-lake, QC-passed: 478 rows / 46 / 35 blocks, of which chl-a 70 / 8 / 7 and Secchi 14 / 2 / 2. All roles: chl-a 775 rows / 69 blocks. AquaCorr Europe is mostly Caravan-Qual river sites | — | — |

**The binding comparator on Test-S is not in this table.**
- R-10 makes the equal-weight average of the val-selected MDN_B and GBM members a claim comparator for every Test-S
  family, for v1 and v2 alike.
- No dev_v5 number exists for it yet; the `dev_v5m` comparators have not been selected.
- On dev_v4 validation (plan §1.1, post hoc) v1's edge over the average was:
  - Secchi: 27.5 vs 30.0, about 2.5 points against 4.7 over MDN_B alone;
  - chl-a: 48.3 vs 49.7, about 1.4 points.
- The Test-S power figures above are therefore **upper bounds**.
- My P estimates use an edge of about 2.5–3.5 Secchi points against the average. At B ≈ 185 and α 0.0083 that gives
  power ≈ 0.2–0.65, depending on shrinkage and on the paired SD against an averaged comparator.

Outstanding count items. These are binding, keys only, and phase 2 must do them **before** the Test-S freeze:
- the dev_v5m split report with per-target Test-S counts;
- the §1.6 scene-disjointness outcome under R-6;
- the small-lake stratum status;
- the Track N MDE status.

---

## 2. What round v2 tried and what it showed

| Arm / step | Outcome (development) | Registry | Information or capacity? |
|---|---|---|---|
| dev_v5: WQP 2015–23 matchups plus the corrected WQP label rule | chl-a 48.565; vs MDN_B −3.925 [−9.075, +0.803]. On dev_v4 it was −4.4 [−13.2, +0.2]: the margin is unchanged and the CI is narrower (val blocks 89 → 112) | `f7b6a622ef1c`, `4eebef69b975`; build `orbit_split_report_dev_v5.json` | More data **of the same kind** helps every model equally. It buys power, not margin |
| §6a seed-variance round (r1, r2) | 49.57 / 51.12: no gain, round winner false | `6e7d3d36dcd6` (extra) | Optimisation variants: nothing |
| §11.6 pixel-level SSL (masked-band pretraining on 34k unlabelled train-role chips) | ssl1 51.25, ssl2 48.97, ssl3 48.53. ssl3 − incumbent −0.032 [−2.89, +3.30]; it holds the best and the second-worst seed | `cd8afa764afb`, `fb7474432753`, rulings 03 | Unlabelled **pixels** add no information. The A2 gate (≥ 1 point) **failed** |
| Context ablation (DOY + location off) | 48.355 vs 48.533 | `00fd8855ade5` | Season and location add nothing on chl-a (consistent with Prasad 2026) |
| +GBM blends | ssl3 + GBM 51.21 (worse) | `cd8afa764afb` (extra) | Blending is not the lever |
| Track-U refits (ssl3, 5 seeds) | done; inner MdSA about 40; no val claim | handoff 11-12 | — |
| Event track E4a | AUPRC 0.8612; derived ≈ direct; the switch cost the ΔBrier separation | `fb7474432753` | The derived architecture is not doing the work |
| Conformal (CQR, cross-fitted) | 95% coverage raw → conformal: chl-a 0.956 → 0.961; TSS 0.916 → 0.953; turbidity 0.908 → 0.940; **Secchi 0.939 → 0.933 (falls)** | `orbit_conformal_val_dev_v5` (64 rows) | Lake-weighted CQR targets lake-level coverage |
| **A0** (seed units + EMA), **A1 c1–c3** (LakeSet-MT) | **not run.** R-19 needs a regenerated v1 candidate that has passed review; the arm `base` blocks are empty (`configs/orbit_v2/a1_c1.yaml`) | — | The only information-bearing arms of round v2 **never ran** |
| dev_v5m build (multi-target join, context index) | first build failed (`f6557d5037b4`); the retry (`28f2882fdcb5`, gate `77c2c0a51fd5`) built `d7bab2a30ee1`. 55,381 rows. **18,106 rows (33%) have no context date**, 31,944 have 1–5 and 5,331 have 6 | `d7bab2a30ee1` | A1's context follows the sampling design. A third of rows get none |
| Comparator campaign on dev_v5m | all 1,528 members fitted (stop rule `9258dea5c7f4` + addendum 01; about 34 CPU-h in 9 compute rows). `select` refused by R-19, so **no comparator validation number exists** | `e307deea7b63` … `16889c430e91` | Parity references are ready |
| Track N selection cells | TP `valxval_lake` 1,418 / 111; TN 740 / 53; DOC → `valxany_lake` (99 / 24) | `da475214978b` | — |
| aCDOM(440) | declared skip: 29 fit values < 200 | `a04da50c1a3b` | — |
| A2, A3, A4 | not funded. A2's gate (a) failed; (b) waits for A1 | amendment §3.8 | — |
| Pre-test review of the v1 candidate | `fix_then_rereview`. B-01: an empty intersection gave p = 0.0. Fixed; rulings 03 (R-01..R-06) implemented. **The re-review has not been run** | `88ce2d5ed847`, `d29f463324a7`, `b7d39c91a81d`, `a64dff4815d5`, `3c3cbefee051` | — |

**What round v2 says.**
- Every arm that changed capacity, optimisation, pixel-level pretraining, blending or context features moved
  validation chl-a by ≤ 0.2 points.
- Per-seed spread (5.7 points) and the persistent per-lake bias dominate.
  - The dev_v4 oracle (plan §1, F2) removes each lake's mean residual and takes 48.3 → 26.1.
  - The 0.85–0.89 residual correlation across SatWQ, MDN_B and the GBM says all three share one information floor.
- The arms that bring new **information**, rather than capacity, have not been tested. That is the case for continuing
  A0/A1 and for the round-3 proposal.

---

## 3. Open defects touching M2, with the fix plan (first in phase 2)

### 3.1 Governance and the v1 freeze path (W8, plus one new finding)

1. **The candidate on disk is unbound (W8).**
   - `docs/preregistration/orbit_freeze_candidate.json` is sha256 `5a900f3efcdee3ca…`, created 2026-11-14T03:37:17,
     scoring code `dd239bde…`.
   - The binding row `3c3cbefee051` names `bd0dcacc6b77842c…` (created 02:22:20, scoring code `a62e55c1…`).
   - Between the two, `sentinel/models/orbit/evaluate.py` (mtime 02:50:54) and `scripts/eval/orbit_test.py` (02:53:54)
     gained the R-07/R-08/B-02 changes:
     - `MIN_COMMON_ROWS = 20`;
     - `ScoreFloorError`;
     - per-stratum containment;
     - `SKIP_VALUE = 0.0` rows under `mdsa_skipped` and `mdsa_diff_skipped_vs_*`;
     - all-or-nothing registration.
   - **No ruling file records them.**

   Fix:
   - (a) The lead rules on R-07/R-08/B-02 in a new 0444 file, `orbit_arch_v2_lead_rulings_04.md`. Recommend asking
     whether `SKIP_VALUE = 0.0` is safe for registry consumers: the Console banner counts rows (W9), and a
     `value = 0.0` row could be read as a perfect MdSA. NaN plus a metric-name-only skip is safer.
   - (b) The lead commissions the **re-review** that the 11-13 verdict required, on the current candidate.
   - (c) M2 writes one **script-file** binding row, current selection ↔ current candidate sha ↔ scoring-code sha. It
     cites `3c3cbefee051` as stale; no row is edited.
   - (d) The FREEZE step records the triple (R-02).
2. **Dry-run triplicates (W8).** `orbit_dryrun_dev_v5` holds four timestamp groups forming three 1,639-row sets, none
   with `supersedes`:
   - 2026-11-12 04:2x: incumbent, scorer `377186f9…`;
   - 2026-11-13 05:4x–05:5x: ssl3, same scorer;
   - 2026-11-14 08:3x: ssl3, post-fix scorer `2e992b89…`.

   Fix: one script-written index row naming each set, its selection and its scorer sha, and naming the 11-14 set as
   the one matching the current candidate.
3. **Pinned files still 664 (W8).** `orbit_protocol.md` and `orbit_split_v3.json`. The track file is 0444 since R-04.
   Fix: the lead chmods them 0444 at the freeze.
4. **NEW — the v1 scoring-code hash does not cover the look's runtime import closure.**
   - `guard.frozen_files()` = `FROZEN_GLOBS` + `SHARED_CODE` + `EVENT_CODE` (45 files).
   - The look imports `sentinel.models.orbit.data`, which imports `wqp_surface`, which imports
     `sentinel.data.matchups`. Its module code runs at look time. Frozen functions call into it (`check_depth_read`
     uses `M.DEPTH_EXEMPT` at l.305; `load_results` calls `M.load_wqp`), although the look path itself calls only
     `apply` → `load_side`.
   - `testlook.py` imports `sentinel.models.sonde.guard`. `sentinel/core/paths.py`, which decides which files are read,
     and `sentinel/core/registry.py` are executed too.
   - None of these is hashed. `tests/test_orbit_testlook.py` checks only the **event** import closure (l.225); the v2
     look has a full-closure test (`tests/test_orbit_v2_looks.py` l.310). The 11-13 pre-test review recomputed the 45
     pinned files but did not report on the closure.
   - Consequence: a change to `matchups.py` (such as the W6 fix) or to `paths.py` would not move the v1 hash. The data
     pins limit the damage to code behaviour, not file content.
   - This is my finding; the re-review should confirm it.

   Fix (lead's choice):
   - (i) add the full runtime closure to `SHARED_CODE`. This is a v1 edit before the freeze, so under R-4 it
     regenerates the candidate and needs a re-review; or
   - (ii) leave the candidate alone and, at the freeze, register a script-written closure row: the sha256 of every
     module in `sys.modules` after a dry-run import of `orbit_test.py`. The look then refuses if any differs.

   I recommend (ii), because it does not move the candidate.
5. **R-03, R-04, R-05 and R-06 are implemented** (verified in code):
   - `arm.ARM_SCHEMES` and the registry-checked `selection_registry_row` / `candidate_sha256`;
   - the track file is 0444 and checked in `load_freeze`;
   - tests `test_load_freeze_verifies_the_track_file` and `test_verify_weights_refuses_a_changed_artifact`;
   - `cell_empty` rows.

   Phase 2 re-runs the orbit test suites before the re-review; they were not run in phase 1.
6. **Failing guards.**
   - No M2 test failed in the 11-24 full run (2,729 of 2,746 passed).
   - The one related failure is M7's `test_lite.py::test_scoring_hash_covers_scorer_import_closure`. It is drift caused
     by M2's `wqp_surface` → `matchups` import entering the Lite scorer's closure.
   - It is M7's file and is not touched by M2. It matters only for a Lite re-score.
   - It is the same mechanism as item 4.

### 3.2 Numbers without preserved code (W3)

**80 rows of M2 experiments** were written from stdin (`script = …/-`).

75 are M2-engineer rows:
- 67 `orbit_archv2_keycounts`;
- both selection rows `6e7d3d36dcd6` and `cd8afa764afb`;
- the cost row `fb7474432753`;
- the binding row `3c3cbefee051`;
- `declared_skip`, `track_n_selection_cells`, `comparator_stop_rule` and `authority_correction`.

The other 5 are lead or gate rows: build gates `1cf72ffc94ad` and `77c2c0a51fd5`, retry `28f2882fdcb5`, clarification
`c4b94fe5b587` and power script `6a9381a42a76`.

Six more lead rows came from scratchpad scripts (`51a841e48437`, `9fb9e3f8c3a0`, `d5fbb6d0fb5c`) or `-c`
(`88ce2d5ed847`, `d29f463324a7`, `b7d39c91a81d`).

Fix (M2 rows):
- one script under `scripts/adhoc/orbit/` re-derives each value from saved artefacts and checks it against the row:
  - the §6 selection from the registered compare rows and `final_selection_dev_v5*.json`;
  - the key counts from `orbitv2_testS_keycounts.py` output;
  - the cost numbers from the event rows.
- It then appends one provenance row per original that cites the script's sha256. Append-only; no value changes; any
  mismatch is reported, not patched.

Lead rows are the lead's call.

### 3.3 Data layer (W6), quantified for M2

**(a) Sidecar ingestion (`matchups.py:674`, `root.rglob("*.parquet")`).** Counts from
`orbit_wqp_depth_rule_counts_20261110.json`: samples at JRC-water sites, before scene match and QC.

| Table | Target | Samples | Exist **only** because of sidecar rows | Relabelled with fewer results (sidecar + depth) |
|---|---|---|---|---|
| `s2_wqp_matchups` (2024–25) | chl-a | 120,063 | 4,637 (3.86%) | 7,234 (6.0%) |
| | Secchi | 107,474 | 1,058 (0.98%) | 2,256 (2.1%) |
| | TSS | 53,426 | 694 (1.30%) | 6,954 (13.0%) |
| | turbidity | 91,914 | 3,721 (4.05%) | 13,569 (14.8%) |
| `s2_wqp_matchups_hist` (2015–23) | chl-a | 575,833 | 30,311 (5.26%) | 34,366 (6.0%) |
| | Secchi | 584,186 | 3,959 (0.68%) | 9,695 (1.7%) |
| | TSS | 290,898 | 5,423 (1.86%) | 34,152 (11.7%) |
| | turbidity | 470,943 | 19,762 (4.20%) | 69,687 (14.8%) |
| Test-S part of hist (test role × train/val years) | chl-a / Secchi / TSS / turbidity | 113,204 / 128,854 / 58,973 / 100,254 | 3.90% / 0.41% / 1.82% / 2.87% | — |

With the depth rule as well, labelled chl-a samples fell 8.8% (2024–25) and 10.4% (2015–23). Headline cell:
- chl-a 669 → 615 rows, 87 → 84 blocks;
- TSS 221 → 166;
- turbidity 490 → 420;
- Secchi unchanged.

**What the fix changes for M2: no M2 label since dev_v5.**
- Every dev_v5 / dev_v5m / Test-S / headline label goes through `wqp_surface.apply` and the pinned side table
  (`8ed6a309…`).
- `orbit_v2/targets.py` skips the sidecars (l.240).
- dev_v1–v4 numbers used the contaminated labels; this is disclosed (RESULTS l.470).

But the fix interacts with frozen M2 artefacts, so phase 2 must respect the following:
1. Rebuilding `s2_wqp_matchups*` with a fixed loader would change the `wqp_matchups` content pin (`f29d9f22…`). The v1
   look would then refuse.
2. `wqp_surface.load_results` raises when its own read differs from `load_wqp` (l.133). Once `load_wqp` skips `_*.parquet`, the
   side table can never be rebuilt by the frozen v1 code.
3. Consequence: **apply the shared fix only after `M2/test` and `M2S/test` are sealed.** Rebuild no pinned table before
   then. Make every round-3 M2 build take labels only through `wqp_surface.apply` or `orbit_v2.targets`, never through
   `load_wqp` directly.

**(b) WQP cross-station pseudo-replicates (new count for M2).** Script 2 (Appendix A) ran on dev rows only.

| | Pairs: same date, ≤ 100 m, different stations | Identical value | Rows involved | Share of labelled WQP rows |
|---|---|---|---|---|
| chl-a | 623 with both values | 334 (298 cross-organisation) | 657 | 2.73% |
| Secchi | 986 | 863 (758) | 1,687 | 4.15% |
| TSS | 130 | 90 (89) | 180 | 1.48% |
| turbidity | 147 | 47 (43) | 94 | 0.55% |

For chl-a and Secchi these rates are about 5–8× the review's 0.19–0.53%, which was measured on its own population;
turbidity falls within it. M2's de-duplication (`data.dedupe`) merges AquaCorr↔AquaCorr within 20 m and
AquaCorr↔WQP within 100 m, but **never WQP↔WQP**. Role-block bootstrap CIs remain valid (the duplicates sit
inside one block); point MdSA double-weights about 3% of rows.

**(c) NEW — cross-role pseudo-replicates (a small leak).**
- 11 of the 1,331 pairs straddle roles: 6 train×train–val×train and 5 train×val–val×val.
- 3 chl-a and 6 Secchi pairs carry **identical** values. That is at most 9 validation rows (≈ 0.06%) whose label is in
  the training set.
- Validation only; no test number exists.
- Fix:
  - a keys-only count of the same pattern between Test-S and headline rows and any fit or inner row (same date,
    ≤ 100 m, values not read);
  - if it is non-zero, a dated pre-look addendum makes "drop those rows" the primary cell for Test-S (amendable
    before the Test-S freeze) and a declared sensitivity for M2/test (the frozen protocol cannot change).
  - For round-3 builds, add WQP↔WQP same-date ≤ 100 m merging (one row, median label) to the new data version only.

### 3.4 Unreported results and RESULTS.md (W1, W2)

- **W2d, line 173:**
  - delete "the conditional branch … has not been run". It ran: track-U ssl3 s0–s4; `events_final_v5s` (1,384 rows);
    conformal (32); dry runs on 11-13 and 11-14.
  - Replace "97 configurations scored on validation" with the two definitions of §1.3.
  - Qualify "separates from the GBM comparators": true against the val-selected GBM-imagery-context and GBM-imagery,
    not against the inner-selected one (−8.815 [−18.257, +0.126], p 0.056).
  - Add Secchi to the conformal sentence (0.939 → 0.933).
  - Add "ssl3 beats MDN_B in 2 of 5 seeds (incumbent 4 of 5)" and the paired ssl3 − incumbent −0.032 [−2.89, +3.30].
- **W1:** add RESULTS entries for:
  - chain9 / the switch (with its mandatory sentences);
  - the dev_v5m build and the failed build;
  - the comparator campaign (complete, not selected);
  - the pre-test review B-01 and rulings 03;
  - the declared aCDOM skip;
  - the three dry-run sets.

  Negatives included. Written in phase 2, after the lead approves the text.

### 3.5 Stamped rulings that bind round 3 (constraints, not defects)

- **R-6.** Every chip read in fitting, selection or pretraining of **any** arm, context chips included, joins the
  Test-S scene-disjointness reference set. A round-3 arm must therefore exclude every Test-S scene key from what it
  reads in fitting (keys only), or it changes the primary cell for v1 too.
- **R-9b.** "No later build or top-up adds a chip of a test-role water body dated ≤ 2023-12-31." Read literally, this
  forbids an imagery-only archive for Test-S lakes (rank 3, Archive-SSL).
- **R-19, R-20.** A0 and A1 wait for the reviewed v1 candidate; their caps are filled.
- **R-22.** An arm stamped after the `M2/test` claim cannot enter the Test-S v2 selection.
- **R-25.** No imagery download in round v2; derived dev_v5m artefacts ≤ 10 GB.

### 3.6 Phase-2 step 0, in order (no validation number before these close)

1. The lead's R-07/R-08/B-02 ruling and closure decision (§3.1.1 and §3.1.4).
2. The W3 provenance script and rows (§3.2).
3. The dry-run index row.
4. The orbit test suites re-run.
5. The independent re-review of the current candidate, then the binding row.
6. The keys-only cross-role pseudo-replicate count for the test cells (§3.3c).
7. The round-3 addendum, drafted and **stamped before the `M2/test` claim** (R-22).
8. FREEZE_orbit.json (lead), then the `M2/test` and `M2U/test` looks.
9. R-19 opens: A0 and A1 base blocks are filled (R-02 candidate sha), comparators `select`, then A0 → A1 → round-3 arms.
10. Binding Test-S counts and power (`orbit_power_S_dev_v5m`), then the Test-S freeze candidate, review, and `M2S/test`.
11. RESULTS.md corrections (W1, W2).
12. The shared W6 loader fix, but only after the `M2S/test` seal.

---

## 4. Literature check, dated 2026-12-07

How it was done:
- One helper ran WebSearch and WebFetch; its search budget ran out partway, after which it opened only known URLs.
- I read `docs/novelty_checks/orbit_2026-10-24.md` and `orbit_trackN_2026-11-10.md`.
- Blocked: ScienceDirect, OpenReview, EDI. No Scholar or Scopus query was run.
- Scratch notes: `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/m2r3/lit/notes.md`.

### 4.1 Strongest published methods for this task and metric

| Method | Reported numbers (metric, split) | Code / re-run on our split | Tag |
|---|---|---|---|
| MDN, Pahlevan et al. 2022, RSE 270:112860, doi:10.1016/j.rse.2021.112860 (multi-parameter) | MSI, random 50/50: chl MdSA 29.2%, TSS 32.1%. **Leave-one-source-out (35 sources): chl median 48.3%, TSS 48.2%.** In-situ Rrs, so no AC error. On ACOLITE MSI matchups "neither MDN nor OC3 viable" for chl | github.com/STREAM-RS/STREAM-RS; MDN-STREAM (GPL-3.0) ships in-situ-trained MSI/OLI/OLCI weights. **Re-run:** our MDN_B family is retrained on our matchups; the official MSI weights are in the §6.4 descriptive block | [V] |
| MDN, Pahlevan et al. 2020, RSE 240:111604 | MSI chl median abs. % error 24.0%, random 1,000 / 1,943 split; "sensitive to Rrs errors" | as above; BrandonSmithJ/MDN | [V] |
| MDN_B, Smith et al. 2021, Front. Remote Sens. 1:623678 | **Landsat-8 OLI only.** MDN_A about 49% MdSA, random 50/50. MDN_B trained on satellite matchups; numbers only in figures; no lake hold-out. **Our S2 MDN_B is our own port** | MDN code public; retrained by us | [V] |
| MDN vs BNN-MCD, Saranathan et al. 2024, Front. Remote Sens. 5:1383147 | GLORIA, 50:50: OLCI chl 29.5% vs 31.9%. Leave-one-source-out: chl about 40–45%, TSS about 55–60%. MSI matchups much worse | "on request" | [V] |
| BNN, Werther et al. 2022, RSE 283:113295 | > 15% (MSI) better than references at chl ≤ 8; uses uncertainty to choose the AC processor per observation | none found | [V] abstract |
| XGBoost + "residual CNN", Sherf et al., arXiv:2510.24124 v2 | R² 0.79, RMSLE 0.56, MAE 13.5 mg m⁻³ on 2,044 rows / 867 lakes. The CNN acts on a 1-D feature vector and is trained on a random half **of the held-out test set**. No MdSA; no code | — | [V] |
| Spatiotemporal transformer, turbidity, Prasad, Verma, Khan, NeurIPS 2026 CCAI (neurips.cc/virtual/2026/174697) | lake / region / continent hold-outs; lat/lon learns a location correction that fails on another continent; removing 3 coordinate inputs fixes it. No numbers on the page | "released", but no URL found | [V] abstract |
| RF/XGB on GLORIA, Kumari, Alikas, Dev, ICML 2026 poster | chl R² LOCO: RF 0.61, XGB 0.59; aCDOM 0.61 → 0.13; "data, not architecture" | — | [V] PDF |
| LAGOS-US LANDSAT RF, Hanly, Webster, Soranno 2025, Sci. Data 12:1315 | Landsat 5/7/8 C1, whole-lake medians, 13,756 lakes; chl 238,248 matchups; OOB variance explained chl 44.1%, Secchi 63.7%. Not lake-blocked | Zenodo 14164583 (CC BY 4.0, 6 GB) | [V] metadata |
| Secchi, Landsat, Rubin et al. 2021, Remote Sens. 13:1434 | 10% of lakes held out: RF pseudo-R² **0.05** | github.com/steeleb/Rubin_etal_repository | [V] |

**Bottom line.**
- No 2024–2026 deep S2 model with released code and a lake-blocked evaluation was found.
- The strongest re-runnable published method for S2 chl-a on unseen lakes remains the MDN family, retrained on our
  split (MDN_B). The official weights are a descriptive reference.
- For Secchi, no published S2 model with code and a lake-blocked evaluation was found.
- One bar-raising point that we must apply to ourselves: the MDN papers run on **ACOLITE / POLYMER Rrs**, while our
  MDN_B runs on Sen2Cor L2A. Wherever AquaCorr's ACOLITE-DSF Rrs exists, an "MDN_B on ACOLITE" member belongs in
  the MDN_B family of any arm that reads ACOLITE (§7.1).

### 4.2 Deep and foundation models, 2024–2026

| Work | Relevance | Tag |
|---|---|---|
| AquaSent-TMMAE (Lee 2024, KDD DeepSpatial workshop) | temporal multispectral MAE on 3.48 M S2 water images; binary chemistry labels; state hold-out AUROC 0.864 vs SatMAE 0.821 | [V] PDF |
| Jeong 2026, Env. Model. Softw. 197:106817 | self-supervised reflectance reconstruction, S2 chl, 2 lakes | [V] abstract |
| Ma 2025, Sensors 25:6483 | CNN-RF on 9×9 S2 patches, 4 lakes, split not by lake | [V] |
| Foundation models (Prithvi-EO-2.0, Clay, SatMAE, Galileo, Copernicus-FM, AlphaEarth, SSL4EO) | **no inland chl / TSS / turbidity / Secchi use found**; Prithvi on OLCI is for ocean chl only | [V] / [U] |
| Hyper-VAE (Lou 2025, arXiv:2504.13476); Hyper-MoE-VAE (Bai 2026) | hyperspectral; claims to beat MDN | [V] / [U] |

### 4.3 Novelty check of the round-3 components

| Component | Status (queries) | Closest prior art | Difference |
|---|---|---|---|
| a. Single-date retrieval conditioned on a set of the same lake's other acquisitions, tested lake-blocked | **not found** (5) | Prasad 2026 (inputs unclear; full text blocked); AquaSent-TMMAE (temporal pairs in pretraining only); Adil 2025 (forecasting) | permutation-invariant multi-sensor history set at retrieval time, lake-blocked, against MDN_B and GBM with history summaries |
| b. Joint multi-sensor model with SRF-aware inputs | **partly found** (4) | Arias-Rodriguez 2023 (HLS → ELM/RF, random CV) [V]; Pahlevan 2022 (one MDN per sensor) [V]; Warren 2021 (MSI↔OLCI alignment, no ML) [V] | one model across S2A/B and L5/7/8/9 with SRF-centroid wavelength tokens, tested on unseen lakes |
| c. AC-uncertainty-aware (multi-processor) inputs | **partly found** (4) | Smith 2021 (ρs + ancillary) [V]; Werther 2022 (BNN picks the AC) [V]; C2RCC [V] | Sen2Cor pixels and ACOLITE window statistics as two token views, with view dropout, at unseen lakes |
| d. Shoreline / land context | not found (2; low confidence) | LAGOS-US (whole-lake medians beat shore buffers) [V] | A1 c3 already tests it |
| e. SSL on S2 water archives | partly found (4) | AquaSent-TMMAE [V]; Jeong 2026 [V]; our own ssl3 (null) | lake-level masked-date SSL (rank 3), not pixel-level |
| f. Lake embedding from unlabelled imagery for unmonitored lakes | partly found (3) | Willard 2021 meta-transfer for temperature [V]; Guo 2026 [V] | — |

A dated file `docs/novelty_checks/orbit_round3_2026-12-07.md` is required before any "novel" or "first" wording. It
is a phase-2 deliverable; I was not allowed to write it in phase 1.

### 4.4 Data sources found or confirmed

- **AquaCorr-Global v1.0** (Zenodo 10.5281/zenodo.21927415; CC BY 4.0; 2026-08-14; NASA GSFC / SSAI):
  - **on disk** at `sentinel_data/processed/aquacorr_global/aquacorr_matchups.parquet` (384 MB), plus the
    `aquacorr_rrs_spectra.zarr.zip` site × time tensor;
  - 1,984,387 same-day matchups: L5 467,730; L7 663,844; L8 292,038; L9 38,275; S2A 280,036; S2B 242,464;
  - 935,740 pass QC; one ACOLITE-DSF processing (v20221114.0) across all sensors;
  - regions: US CONUS 1,622,857 rows; Europe 323,732 (25,107 sites); other 37,526. After QC-pass, in-lake and
    non-buffer filters, Europe keeps only 4,933 rows ≤ 2023 across all roles (§1.5): it is mostly river sites;
  - not peer-reviewed;
  - [V] by the helper; the audit file was read by me (`processed/aquacorr_global/audit.json`).
- LAGOS-US LANDSAT: 20.8 GB, CC BY 4.0, no WQP identifiers or coordinates. **Not proposed**; AquaCorr already holds
  AquaSat v1 and AquaMatch.
- AquaMatch chl release: CC0, no remote-sensing matchups.

---

## 5. Diagnosis: why M2 is not SOTA now

Ranked by evidence.

1. **Information, mainly per-lake bias and AC.**
   - About half of the chl-a MSE is a persistent per-lake bias. With the oracle per-lake mean residual removed,
     48.3 → 26.1 on dev_v4.
   - Residuals of SatWQ, MDN_B and the GBM correlate 0.85–0.89.
   - Every model's error rises with Sen2Cor AOT (plan §1, F2/F4, development diagnostics).
   - Round v2 confirmed the inputs are exhausted: unlabelled pixels +0.03, context ±0.2, capacity and seed-variance
     configurations nothing (§2).
   - The two inputs no SENTINEL model has used are:
     - (i) the lake's **history**: dates other than the matchup day, which A1 only touches for 67% of rows with up to
       6 dates;
     - (ii) a **second AC view** of the same acquisition.

     Both are on disk in AquaCorr (§4.4).
2. **Data size and diversity.**
   - 27,464 train-role × train-year rows (fit + inner) over 4,238 water-body units, and 4,250 distinct lakes across all
     dev roles (`orbit_split_report_dev_v5.json` `cells_all_rows`). Lake diversity is what an unseen-lake test rewards.
   - AquaCorr adds Landsat-era lakes (1984–2014) that S2 never matched. Of 1.46 M Landsat matchups, the QC-passed,
     in-lake, non-buffer, **train-role** rows ≤ 2023 are:
     - L5/7: 101,971 rows over 5,080 water bodies;
     - L8/9: 22,920 rows over 2,847 water bodies;
     - against AquaCorr's own S2: 38,695 rows over 2,939 water bodies (Appendix A, script 5).
   - In the ≤ 2021 fit block, Landsat raises the in-lake training water bodies from 2,646 (S2 only) to 5,604
     (Appendix A, script 7).
3. **Test power.**
   - Headline chl-a MDE80 8.3 against a validation edge of 3.96 (power 0.26).
   - Test-S lowers the chl-a MDE to about 5.7–6.8: still above v1's edge, but within reach of an arm that adds 2–3
     points (power 0.77–0.89).
4. **Variance and the per-seed rule.** v1's single networks spread 5.7 points, and only 2 of 5 beat MDN_B. A0's
   3-network seed units, approved with parity, are the stamped remedy.
5. **Not capacity.** d128 was worse (dev_v3), and +GBM blends were worse.

**Secchi is the partial exception.** v1 already clears the §15.1 shape on validation against MDN_B and the GBM in
every seed, and Test-S gives power ≈ 0.95 against MDN_B at the validation effect (0.64 after 30% shrinkage).

But R-10's MDN_B + GBM average is also a claim comparator. On dev_v4 validation v1 led it by only about 2.5 points, so
the realistic P is about 0.35, not about 0.6.

Even so, the fastest honest route to an M2 label is **to take the looks**, together with the cheap A0 seed units. A new
architecture would need about 3–4 points over v1 to clear the averaged comparator on chl-a.

---

## 6. Decision: the pending headline v1 look

**Take it. It is not moot.**

1. **Rules.**
   - Lead round rule 4 ("nothing already queued is delayed") and R-22 ("M2S/test is run for v1 and v2 whatever the
     M2/test outcome") apply.
   - The look is pre-registered (protocol v0.4, with the candidate reviewed under it). Withdrawing it now, after
     validation shows chl-a will probably fail, would be outcome-dependent: the file-drawer pattern that rule 3 forbids.
2. **It is informative.**
   - It is the strict claim: unseen lakes × **future** years.
   - H2 Secchi has power about 0.74 at the Holm α. A rejection would be a secondary result, and §7a ties the headline
     "SOTA" label to H1 chl-a.
   - The event track (E-H1/E-H2), Test-B 2026 and Track U are pre-registered.
3. **It is on the critical path.** R-19 holds A0 and A1 until the reviewed v1 candidate exists, and v1 is an arm of
   Test-S.
4. **What it costs.** The 2024–25 test-role block becomes spent. Round-3 models then need Test-S, Test-L or
   Test-C, which this plan provides for.
5. **Condition (R-22).** Stamp the round-3 addendum before the claim. It is zero-GPU text that fits inside the one to
   two days the pre-look fixes need (§3.6), so the look does not slip.

---

## 7. Proposals

Ranking by expected P(scoped label) per GPU-hour, as the brief asks. The P values are my subjective estimates, made
before any result, and include winner's-curse shrinkage.

| Rank | Candidate | P(scoped label) | GPU-h | P per GPU-h | CPU-h | New data | Lead or user needs |
|---|---|---|---|---|---|---|---|
| 1 | **SatWQ-Atlas** (§7.1) | ≈ 0.20–0.25 | 25–30 | ≈ 0.007–0.010 | 55–80 | 0 GB (AquaCorr on disk) | reserve Test-L; approve `dev_v6a` |
| 2 | SatWQ-SceneRef (§7.2) | ≈ 0.03 | 6–8 | ≈ 0.004–0.005 | ~5 | 0 GB | gate (coverage count) |
| 3 | SatWQ-Archive-SSL (§7.3) | ≈ 0.05–0.08 | ~25 | ≈ 0.002–0.003 | 40–60 | 0.7–2.2 GB imagery | R-25 exception; R-9b ruling |
| pending | A0 (stamped) | ≈ 0.05–0.10 (chl-a, as v2) | 3 | ≈ 0.02–0.03 | — | — | R-19 |
| pending | A1 c1–c3 (stamped) | ≈ 0.05–0.10 | 16 | ≈ 0.003–0.006 | — | — | R-19 |

Ranks 2 and 3 are within each other's uncertainty. Every new arm enters the **single** stamped v2 selection for
`M2S/test`, so Holm stays over 2 arms. It must therefore be stamped before the `M2/test` claim (R-22), and its tie order
is fixed in the addendum: A0, c3, c2, c1, SceneRef, Archive-SSL, Atlas.

### 7.0 Pending round-v2 arms: continue or kill

| Arm | Decision | Why |
|---|---|---|
| **A0** (v1 recipe, 3 seed units × 3 inits + EMA; cap 1) | **Continue (first)** | About 3 GPU-h. It makes the per-seed rule reachable on chl-a: v1 passes 2 of 5 single networks, but the unit is an ensemble, as MDN_B's is. It is also the control that attributes A1 and Atlas. Best P per GPU-h of anything here |
| **A1 c1–c3** (LakeSet-MT; cap 3) | **Continue as stamped** | About 16 GPU-h. The only stamped test of lake context + ring + multi-target, and the carrier of Track N (§2.7). c1 uses lat/lon, which ctx-off evidence and Prasad 2026 argue against, but the caps are stamped (R-20) and dropping it after seeing related numbers is discretion I do not recommend |
| **A2** (IOP-lite) | **Kill for round 3** | Gate (a) failed (SSL +0.03 < 1 point). Constants unverified; about 18 GPU-h; the same single-date inputs that hit the floor |
| **A3** (L1C dual stream) | **Kill; superseded** | It needs L1C (requester-pays or a credentialed source). Atlas's ACOLITE view gives a second AC view with no download |
| **A4** (AlphaEarth prior) | **Kill** | A static prior given to every model under parity; no inland evidence found (§4.2) |
| Track G draft (EEA / SYKE / SLU downloads) | **Keep unfunded** | I checked whether AquaCorr's Europe rows could replace it without a download. They cannot: 70 test-role in-lake chl-a rows in 7 blocks (§1.5). A non-US block still needs the drafted downloads, licence checks and their own amendment. That is weeks, and it is outside this round |

### 7.1 Rank 1 — SatWQ-Atlas: cross-sensor, dual-AC, lake-history model on AquaCorr-Global

**Architecture.** What is new: one network over every sensor and processor, a history set at retrieval time, and two AC
views. Every constant is to be fixed in the addendum; none is tuned.

1. **Band token** = MLP(asinh(ρ / 0.01)) + Linear(sinusoidal SRF-centroid λ) + E_processor (Sen2Cor | ACOLITE), the
   v1 token plus one embedding.
   - ACOLITE Rrs is converted to ρ_w = π·Rrs.
   - SRF centroids for L5 TM / L7 ETM+ / L8–9 OLI come from the USGS RSR tables. They are constants to verify, like
     the pinned S2 `gloria/srf_info.parquet`.
2. **Acquisition views**, through the shared v1 spectral encoder (3 layers, d 64, initialised from the frozen v1):
   - (a) the Sen2Cor pixel set (S2 rows with our chip, up to 64 pixels);
   - (b) the ACOLITE window as one pseudo-pixel, with per-band std/cv as token side inputs (every AquaCorr row; about
     60% of S2 dev rows).
   - **View dropout** 0.3 each, never both.
3. **Lake-history set H(w, t):**
   - Members: the same frozen-rule water body's other AquaCorr acquisitions, any sensor, QC-passed, dated ≤ 2023-12-31,
     |Δt| ≥ 3 d. Same split role (R-7 analogue). Spectra only, never a label.
   - K ≤ 32: the 16 nearest in |Δt|, then up to 16 spread across years by a seeded hash of (water body, date).
   - Token = acquisition embedding + MLP(geometry, Δt, DOY).
   - Aggregation: 2 SAB + PMA → ℓ.
   - Whole-set dropout 0.3; a learned empty token; **no count feature**.
   - For test rows, H is read only inside the claim.
4. **Fusion** LN-MLP([target, ℓ, target − Wℓ, geometry, DOY]). **Coordinate-free.**
5. **Heads:** K = 5 Gaussian mixtures for chl-a, Secchi, TSS and turbidity-NTU. Masked NLL, weights 1.
6. **Seed units:** 3 inits + EMA 0.999 (amendment §3.2 / R-17). Learning rate, batch, epochs, patience, dropout and
   early-stopping cell are the frozen v1 configuration's, recorded by candidate sha (the R-19 analogue).
7. **Test-time inputs.** Inside the `M2S/test` claim the protected loader also reads AquaCorr spectra of test-role
   lakes, for H and the ACOLITE view. It never reads an AquaCorr or Test-L label. `aquacorr_matchups.parquet` joins the
   M2S content pins (R-21).

**Falsifiable claims, and the ablation that switches each novelty off.** Ablations are non-selectable, 1 unit each.

| Claim (what a GBM lacks) | Ablation | Falsified if |
|---|---|---|
| C1. Wavelength-continuous tokens let Landsat-era lakes inform S2 retrieval. In a GBM that pools sensors, every split on a red-edge band is learned from S2 rows only, and transfer happens only through harmonised shared-band columns | (A-a) S2 rows only; (A-b) per-(sensor, band) one-hot band embedding instead of λ | (A-b) ≈ Atlas within 1 point, or Atlas − (A-a) ≤ GBM-pooled − GBM-S2-only (descriptive interaction) |
| C2. A lake's multi-sensor matchup history carries lake-bias information beyond per-band climatology summaries | (A-c) history off | Atlas − (A-c) < 1 point, or GBM + history summaries matches Atlas |
| C3. Two AC views reduce AC-driven error | (A-d) ACOLITE view off at inference | Atlas − (A-d) < 0.5 point |

**Data (sized).**
- New data version `dev_v6a` = dev_v5m plus AquaCorr rows (on disk; **0 GB downloaded, no imagery**).
- Training pool (keys-only counts, Appendix A, scripts 5 and 7): AquaCorr QC-passed, US CONUS, non-buffer, **train-role**
  water bodies, fit time block ≤ 2021, every sensor. In-lake train-role rows ≤ 2023:

  | Sensor | Rows | Water bodies | Of which chl-a / Secchi |
  |---|---|---|---|
  | S2 | 38,695 | 2,939 | 24,657 / 24,073 (largely duplicates of our WQP rows; de-duplicated) |
  | L8/9 | 22,920 | 2,847 | 11,856 / 14,815 |
  | L5/7 | 101,971 | 5,080 | 34,579 / 79,796 |

  Fit block only (≤ 2021, train role, in-lake; Appendix A, script 7):
  - S2: 28,199 rows over 2,646 water bodies;
  - L8/9: 18,425 rows over 2,607;
  - L5/7: 100,813 rows over 5,036.

  The Landsat rows add about **119k labelled train-role lake rows**, 4–5× dev_v5's 27,464 train × train rows, before
  de-duplication and label rules. They roughly **double the training lakes**: 5,604 distinct in-lake water bodies
  across all sensors, against 2,646 for S2 alone. Non-lake rows (L5/7 233,069 in all) can be added under the same
  rules.
- Validation-role rows ≤ 2023 are used for selection only.
- Drop (keys only):
  - every protected row: test-role in any year, and any role dated ≥ 2024;
  - every row and history member, of any sensor, whose (date, MGRS tile containing the site) equals a **Test-S scene
    key**, so R-6's reference set is unchanged. Same-day atmosphere over the same tile is the R-6 concern, whatever the
    sensor;
  - AquaCorr rows within 100 m and on the same date as a dev_v5m row (the WQP label-rule row is kept);
  - WQP↔WQP pseudo-replicates (merged, §3.3b);
  - GLORIA-sourced rows (in the pretraining corpus);
  - any site within 100 m of the 729 reserved M1 sonde sites (`sonde_newsites_list.json`).
- Labels, fixed before any value is read:
  - AquaMatch / STORET-derived rows take the `wqp_surface` side-table value when their sample key matches, and are
    dropped if the side table drops them;
  - other sources take AquaCorr's value only when `*_outlier` = 0, the unit is stated, the protocol §2.1 range holds,
    and turbidity is NTU-class.
- Derived size about 1–3 GB, under a 5 GB cap proposed for `dev_v6a`. The disk has 142 GB free against the 60 GB floor
  (`df -h`, 2026-12-07).

**Unseen test blocks.**

1. **Test-S (existing reservation).** Atlas enters the stamped §3.6 v2 selection, with the tie order of §7.
   - Kill rule, the same as §3.7: ≥ 2 MdSA points better than frozen v1 on **both** val chl-a and Secchi
     (`valxval_lake`, common rows).
   - MDE as §1.5; power 0.77–0.89 if Atlas carries +2 to +3 points on chl-a.
2. **Test-L (new; defined now, before any result, from counts).**
   - **Practical reason:** retrospective reconstruction of multi-decade (1984–2023) clarity and chlorophyll histories at
     unmonitored lakes from the Landsat archive. That is the Test-S use case, extended to the sensor that covers the
     pre-2015 decades. It is harder: no red-edge, older 8-bit TM/ETM+ radiometry.
   - **Rows:** AquaCorr Landsat (L5/7/8/9) QC-passed, in-lake, non-buffer rows of **test-role** US water bodies (frozen
     split v3), dated ≤ 2023-12-31.
   - **Exclusions** (keys only):
     - any site-date with an S2 matchup of the same site and date (no label counted twice across tracks);
     - EPA NLA 2022 site-dates (the M5-X X-L block shares turbidity);
     - GLORIA-sourced rows;
     - sites within 100 m of reserved M1 sonde sites.
   - **Endpoints:** chl-a and Secchi, Holm over 2, under the intersection–union form of amendment §6.2 with the
     per-seed-unit rule. TSS is descriptive. Sensor strata (L5/7 vs L8/9) are descriptive.
   - **Inputs:** the ACOLITE view + history. For test lakes, H is read only inside the claim.
   - **Comparator selection cell:** val-role US lakes × Landsat × ≤ 2023 (the `valxany_lake` analogue). It is fixed now.
   - **Look:** `M2L/test`, after `M2S/test` is sealed. No Test-S per-row or per-lake result informs any Test-L
     decision (the R-22 analogue).
   - **Arm:** Atlas only, so there is no arm multiplicity.
   - **Descriptive, pre-declared:** frozen v1 applied zero-shot to Landsat ACOLITE spectra through its wavelength
     tokens. This is the only cross-sensor transfer number a GBM or MDN_B cannot produce without retraining. It carries
     no claim.

Test-L counts, keys only: QC-passed, in-lake, non-buffer, test-role US water bodies (rows / water bodies / role blocks).

| Cell | Any target | chl-a | Secchi | TSS |
|---|---|---|---|---|
| L8/9, 2013–2023 | 7,216 / 833 / 168 | 3,832 / 647 / 151 | 4,342 / 616 / 122 | 471 / 124 / 69 |
| L5/7, 1984–2012 | 27,985 / 1,442 / 245 | 7,715 / 1,042 / 211 | 23,253 / 1,279 / 205 | 1,286 / 319 / 123 |
| **All Landsat ≤ 2023 (union, Test-L)** | **39,283 / 1,662 / 280** | **13,678 / 1,310 / 249** | **30,154 / 1,420 / 230** | 2,033 / 396 / 139 |

Notes on the table:
- The union also holds the L7 rows of 2013–2022, which are in neither sub-row.
- 1,364 union rows share a site-date with an AquaCorr S2 row. The exclusion rule removes them, so the binding counts
  are slightly lower. They are recomputed, keys only, in the Test-L freeze candidate.

Test-L power, a design estimate. I scale the registered S2 test SEs by √(B_registered / B) at Holm α 0.025. The binding
MDE is computed once, by the R-16 method on the Landsat validation cell, before the Test-L freeze.

| Endpoint | L8/9 only | All Landsat |
|---|---|---|
| chl-a vs MDN_B | 6.85 (B = 151) | **5.34** (B = 249) |
| Secchi vs MDN_B | 4.94 (B = 122) | **3.60** (B = 230) |

Two caveats:
- Test-L holds about 25–115 rows per block against about 12 in the S2 val cell. Block-level noise therefore dominates
  and the scaling is conservative.
- Landsat retrieval errors are larger than S2's. The paired-difference SD may be larger too, which works against the
  first caveat.

**Comparators (parity).** All are fitted on `dev_v6a` with the same rows:
- **MDN_B family** (published method, retrained):
  - per sensor (S2 Sen2Cor; S2 ACOLITE; L8/9 ACOLITE, the Smith 2021 form; L5/7 ACOLITE);
  - pooled common bands;
  - + history summaries;

  each with 10 inits.
- **GBM family:**
  - S2-only;
  - pooled, with sensor one-hot and missing bands as NaN;
  - + ACOLITE view;
  - + history summaries (per-band median, IQR and p10/p90 of H's spectra, harmonised bands, no count);

  16-config grid × 3-seed bags, with the selected member extended to a 9-seed bag.
- **Location kNN.**
- **Matched baseline-only ensemble control (X8):** MDN_B + GBM average, a claim comparator under R-10.
- **Descriptive:** official MDN-STREAM MSI/OLI weights on ACOLITE Rrs; season + location GBM.
- **A priori strata, descriptive:** rows with or without an ACOLITE view; with or without history; sensor.
- **Which comparator set each arm faces at `M2S/test`.** This needs a lead ruling (§8 item 7).
  - The stamped §3.5 says v1 and v2 face the same set.
  - The parity members above use inputs v1 does not have (ACOLITE, history). Including them in v1's families can only
    make v1's test harder.
  - My recommendation:
    - v1 and A0/A1 face the stamped `dev_v5m` families (the parity of their own inputs);
    - Atlas faces those **plus** its parity members;
    - every arm is also reported, descriptively, against the other set.
  - This must be fixed in the addendum before any validation number of the new members.

**Cap and cost.**
- 1 selectable configuration (9 networks) + 4 non-selectable ablations (12 networks).
- GPU: about 21 networks × 0.7–1 h ≈ 15–21 GPU-h, plus MDN_B families ≈ 8–10 GPU-h, so **about 25–30 GPU-h**.
- CPU: data build 6–10 h + GBM families 45–70 h ≈ **55–80 CPU-h**. These are thread-hours, as the registry's
  `cpu_hours`. The scaling is from the `dev_v5m` campaign: 672 single-target GBM members took 13 CPU-h on about 55k rows,
  and `dev_v6a` has about 3–4× the rows. Wall time is about 10–15 h at 6 threads, one heavy job at a time.
- Look code for `M2L/test`: a new look with every rule-7 guard and a full import-closure hash, outside the v1 globs,
  plus an independent review.
- Wall clock about 8–10 days after the stamp.

**Kill criteria.**
- (K1) The §3.7-type gate above, for Test-S.
- (K2) Atlas goes to the Test-L look only if, on the Landsat validation cell, **every** seed unit beats every claim
  comparator on the endpoint's point estimate. Otherwise Test-L stays unspent.
- (K3) The (A-a)/(A-b) outcome of C1 is reported. A falsified C1 removes the cross-sensor novelty wording.
- (K4) A training target whose AquaCorr unit or range audit (train-role rows, counts only) fails > 2% is dropped
  before training.

**P(label) and reasoning.**
- Test-S chl-a through v2: ≈ 0.08–0.12. P(Atlas gains ≥ 2 points and is selected) ≈ 0.3, times power with the
  per-unit rule ≈ 0.3–0.4. To clear R-10's averaged comparator, about 1.4 points behind v1 on dev_v4, the gain must
  be nearer 3–4 points.
- Test-L Secchi: ≈ 0.15. The block is powered, but GBMs are strongest on window statistics, and the R-10 averaged
  comparator applies by analogy. So C1/C2 must carry it.
  - Prior evidence is mixed. MDN beat tree models on in-situ Rrs (Pahlevan 2020).
  - RF ≈ XGB, and "data, not architecture", under LOCO (Kumari 2026).
  - Rubin 2021's lake-held-out Landsat Secchi RF reached pseudo-R² 0.05.
- Test-L chl-a: ≈ 0.07 (no red-edge on Landsat).
- **P(≥ 1 Atlas-attributable label) ≈ 0.20–0.25** (the events are correlated). That is about 0.008 per GPU-h.

### 7.2 Rank 2 — SatWQ-SceneRef: same-scene reference waters as an AC prior (stamp gated; cheap)

**Architecture.**
- A0's network (v1 recipe in seed units) plus one input: a **scene reference set** R(s) for the target's scene
  s = (MGRS tile, sensing date).
- Membership: up to 16 other chips in s, from the pinned `aquacorr` / `wqp` stores, of **other water bodies with the
  same split role**. For test rows they are read only inside the claim.
- Each reference token = that chip's centre-3 × 3 water medians (`rw3_B01…B12`, already in the chip index) minus the
  same point's median over its other dates ≤ 2023 + geometry.
- Aggregation: 2 SAB + PMA → scene embedding a_s, fused with the target.
- Coordinate-free, no count feature, whole-set dropout 0.3.

**Claim (what a GBM lacks).** AC residual error is shared across water bodies of one acquisition. A learned,
quality-weighted aggregation of a variable reference set separates it from water change.
- Parity: GBM and MDN_B get the per-band median reference anomaly over R(s).
- Ablation: R(s) shuffled across scenes with the same date distribution. This removes scene specificity and keeps
  the marginals.

**Data.** 0 GB new; chip-index metadata only. Existing stores give a median of 6 other points per scene, and 71.5% of
chips have ≥ 3 (Appendix A, script 4), over 62,475 scenes. The same-role, other-water-body share is not yet counted.

**Block.** Test-S, through the v2 selection; power as §1.5.

**Comparators.** The §3.5 families on `dev_v5m`, plus a "+scene-reference summary" member in the GBM and MDN_B
families; X8 control as Atlas.

**Cap and cost.** 1 selectable + 1 ablation. About 6–8 GPU-h, about 5 CPU-h, about 4 days.

**Gate and kill.**
- **Gate**, a keys-only count before any score: ≥ 50% of Test-S rows in the primary cell fixed by §1.6 must have
  ≥ 3 same-role, other-water-body references. Otherwise SceneRef is not trained. On a scene-disjoint primary cell the
  references can only be other test-role chips.
- **Kill:** the §3.7 rule (≥ 2 points over frozen v1 on both val chl-a and Secchi).

**P(label)** ≈ 0.03 (gate, selection, power against R-10's averaged comparator), about 0.004–0.005 per GPU-h. Second
by the brief's metric only because it is cheap. I would fund it after Atlas, if both its gate passes and Atlas's C3
shows an AC view helps.

### 7.3 Rank 3 — SatWQ-Archive-SSL: lake-level self-supervision on dense imagery archives (stamp gated)

**Architecture.** A1-c2's set encoder, pretrained by **masked-date modelling**:
- Input: a dense, imagery-only archive of train-role lakes (≈ 10k lakes × 24 clear dates 2015–2023, centre 11 × 11 px).
- Objective: predict a held-out date's water spectrum from the other dates plus that date's geometry, AOT and DOY.
- A lake-identity contrastive term is added.
- Then fine-tuned exactly as A1 c2.

**Claim.** Lake-level dynamics learned from unlabelled archives reduce per-lake bias at unseen lakes. A GBM cannot use
unlabelled lakes at all. Ablation: SSL off, which is A1 c2 itself, so the attribution is clean.

**Data.**
- About 0.7 GB (SSL bank), plus ≤ 1.5 GB if the full form is ruled in.
- **Needs the lead:**
  - an R-25 exception, because this is imagery;
  - for the full form, which reads dense archives of Test-S lakes inside the claim, an R-9b scope ruling. Read
    literally, R-9b forbids it.
- Every Test-S scene key is excluded from the bank (R-6).

**Block.** Test-S, through the v2 selection; power as §1.5.

**Comparators.** A1's §3.5 families, including MDN_B (published, retrained) and the GBM families, plus the X8 control
(MDN_B + GBM average). Descriptive: a GBM on the frozen SSL lake embeddings, which shows whether the information is in
the embedding or in the architecture.

**Gate.** Stamp it with Atlas, before the `M2/test` claim, as a **gated** arm. Fund it only if Atlas's (A-c) history
ablation shows ≥ 1 point on validation. If not, the lake-history hypothesis is already falsified on cheaper data.

**Kill.** The §3.7 rule.

**Cost.** Cap 1 selectable + 1 ablation. About 25 GPU-h, plus 40–60 CPU-h of extraction (MPC, as the existing chip
pipeline). About 6–8 days after funding.

**P(label)** ≈ 0.05–0.08, about 0.002–0.003 per GPU-h: it is gated, must beat Atlas and A1 in the v2 selection, and
must clear R-10's averaged comparator.

### 7.4 Not proposed

- Bigger networks.
- EO foundation-model backbones: no inland evidence was found, and the inputs are patch-based.
- OLCI fusion: lakes ≥ 5 km² are 721 of 4,250 dev lakes, and access needs an account.
- LAGOS-US LANDSAT: 20.8 GB, and AquaCorr covers it.
- ±1–3-day matchup windows.
- Any stratum seen on validation (AOT, low chl).
- A "lake-year trophic state" endpoint: it adds multiplicity on the same block.

### 7.5 Order and compute (after §3.6 step 0)

| Days after stamp | Work | GPU-h | CPU-h |
|---|---|---|---|
| 0–1 | v1 freeze and looks (lead); A0 base filled; comparators `select` | ~1 (inference) | ~2 |
| 1–3 | A0 (9 networks); `dev_v6a` build (counts first) | 3 | 8 |
| 2–6 | A1 c1–c3 (27 networks); Atlas comparators (CPU) | 16 | 45–70 |
| 4–8 | Atlas (9 + 12 networks) and MDN_B families | 25–30 | — |
| 8–10 | v2 selection (registered code); binding Test-S counts and power; Test-S candidate; review; `M2S/test` | ~1 | 4 |
| 10–14 | `M2L/test` (Test-L), if K2 passes; its own freeze and review | ~1 | 2 |

Totals: about 47–52 GPU-h, about 65–95 CPU-h (thread-hours), and **about 2 weeks**. GPUs 0, 1, 3–9 are permitted; jobs ≤ 2 h and
checkpointed; Rule 7 card lists. If gated in:
- SceneRef (rank 2) adds about 8 GPU-h and 2 days;
- Archive-SSL (rank 3) adds about 25 GPU-h and 3–5 days, mostly extraction.

Both must be stamped before the `M2/test` claim even if they are never funded.

---

## 8. Needs (decisions)

**From the lead, before phase 2 starts:**
1. A ruling file on the R-07 / R-08 / B-02 scorer changes, including the `SKIP_VALUE = 0.0` semantics. Then commission
   the re-review of the current candidate.
2. The v1 import-closure fix: option (i), regenerate, or option (ii), a closure row at the freeze (§3.1.4).
3. Confirm the decision of §6 and the sequencing: round-3 addendum stamped **before** the `M2/test` claim.
4. **Reserve Test-L now**, before any result, in `sota_campaign.md`, which is the lead's file. Rows: AquaCorr Landsat
   rows of test-role US water bodies ≤ 2023, with the exclusions in §7.1. Also exclude all AquaCorr S2 rows of
   test-role lakes ≤ 2023 from every training set: they sit inside Test-S's reserved space although they are not Test-S
   chip rows. My grep of `sentinel/` and `scripts/` found AquaCorr consumers only in M2 code.
5. Confirm that H2-S Secchi on Test-S is a label-eligible scoped endpoint, as R-17, R-17a and R-18 read. The headline
   protocol §7a ties "SOTA" to H1 only.
6. Approve `dev_v6a`: AquaCorr training rows, the label rule, a 5 GB derived cap, and no imagery.
7. The comparator sets at `M2S/test` (§7.1).
   - The "MDN_B on ACOLITE" member and the GBM + ACOLITE / history members are claim comparators for Atlas (parity).
   - Rule whether v1 keeps the stamped families or also faces these. Mine: keep the stamped families for v1 and report
     the expanded set descriptively.
8. Only if rank 3 (Archive-SSL) is funded: an R-25 imagery exception (≤ 2.2 GB) and the R-9b scope ruling.
9. W6 timing: the shared loader fix after the `M2S/test` seal (§3.3a).

**From the user:**
- Under the stamp procedure, a git commit **and public push** must exist before any freeze on a new track. The Test-S
  and Test-L freezes therefore need the user's push decision and a token. The last push was 2026-12-07.
- No new credentials, licences or downloads are needed for rank 1.

**Shared code:** none for rank 1. New code goes under `sentinel/models/orbit_v3/` and `scripts/*/orbitv3_*`, outside
the v1 and v2 globs. The W6 fix to `sentinel/data/matchups.py` is the lead's (item 9).

---

## Appendix A. Read-only scripts run for this plan

All scripts are under `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/m2r3/`.
None was saved to the repo; phase 2 re-registers anything binding through script files.

1. `reg_inv.py`, `reg_rows.py`, `val_rows.py`, `power_rows.py`, `dryrun_sets.py`: registry reads only.
2. `dup_count.py`: dev_v5 cache (development rows only); WQP pseudo-replicate pairs; values compared for equality and
   never printed.
3. Inline keys-only counts: dev_v5 lakes 4,250; tiles 597; scenes 18,205; lake-area quantiles; non-US dev rows 783.
4. Inline chip-index metadata count: 307,748 ok chips; 266,256 water-ok; 31,631 points; 62,475 scenes; other points
   per scene, median 6.
5. `aquacorr_keycounts.py`: AquaCorr key columns and `*_n_same_day` counts only, with frozen split-v3 roles assigned
   in memory (the shared lake cache is read, never written). Output: `aquacorr_keycounts.log`.
6. AquaCorr ↔ dev join (keys only): 30,727 of 53,136 dev WQP rows match on site_id and date; 31,799 within 100 m on the
   same date.
7. `aquacorr_keycounts2.py`: the second keys-only pass. It gives union block counts for Test-L, same-day S2/Landsat
   site-date overlap (1,364 rows), and train-role ≤ 2021 pool sizes:
   - S2: 91,920 rows, 28,199 in-lake;
   - L8/9: 49,207 rows, 18,425 in-lake;
   - L5/7: 233,069 rows, 100,813 in-lake;
   - 5,604 in-lake water bodies across all sensors, against 2,646 for S2 alone.

   Its per-site role table (keys only) was written to the session scratchpad and deleted after the count. Output:
   `aquacorr_keycounts2.log`.
