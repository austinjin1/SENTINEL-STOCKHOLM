# Static re-check: M1 SENTINEL-Sonde code-pin entry 16 (lead rulings 04: Padrón cost)

**Date:** 2026-12-08 (UTC).

**Reviewer:** the independent Claude agent of the earlier M1 reviews. The re-check was read-only:
- no file was edited except this one;
- no registry row was written;
- nothing was fitted.

**Entry under check:**
- `docs/preregistration/sonde_round3_codepin_16.md`, sha256 `1a16e84c…b093` (equal to `extra.file_sha256`);
- registry row `221a43e40533` (07:54:13Z);
- it supersedes entry 15 (`2755d4fae25a`), stamped `db3de5150096`.

**Lead text:** `docs/preregistration/sonde_round3_lead_rulings_04.md`, sha256 `48513c6f…` (equal to stamp row `67a43c85e781`, `written_by` = lead).

**Integrity:**
- The development gate passes on entry 16's 73 pins, and every executed module is pinned.
- No CV row and no fold exist, and the snapshot gate still refuses.
- Entry 16 still matched the disk when I finished.

**How the entry-15 code was recovered:** from the code snapshot and driver copy of run `20261208T073149Z_cv_smoke_padron_e15`. All 65 overlapping files hash to entry 15's pins.

**Tests:** 4 threads, `nice -n 15`, one file at a time.

## Verdict: **PASS**

| Item | Entry 16 | Evidence | Status |
|---|---|---|---|
| **S4-1:** Padrón arms early-stop on WY2023 only, on the paper's calendar; other arms unchanged | `train_hx.paper15_wy2023` = `paper15` ∩ [2022-10-01, 2023-09-30], picked through `ES_RULES`. `padron.PAPER_SCHEDULE["es_issue_rule"] = "paper15_wy2023"` with no cap, for TFT and RNN-ED, P1 and P2. | **Exactly 23 dates:** 2022-10-01, 10-16, 10-31, 11-15, 11-30 (5 in Oct–Nov 2022), then 2023-01-04 + 15 k through 2023-09-16 (18). **Live configs:** the four Padrón points use `paper15_wy2023` with `es_max_samples` = None. The 12 other configurations (C1, C2, A1–A4, R1, R2, L1, L2, M1, M2) keep `es_issue_rule` = None and the stamped 30,000-row seeded cap. **Test:** `test_wy2023_validation_calendar` checks the count, the first five, the sixth and the last date. | **Done** |
| **S4-2:** TFT on water temperature only; refused on SC and DO with the ruled reason; RNN-ED on all three; comparator table | `sonde_r3_cv._cfg` refuses `padron_tft` for any target other than `temp_c_mean`. Every phase (fit, predict, smoke) builds its configuration through `_cfg`. | **Refusal messages:** for SC, "padron_tft on spcond_uscm_mean: not compared, reason: cost; the published TFT is a stream-temperature method (rulings 04 S4-2)"; DO gets the same message. **Accepted:** the RNN-ED, P1 and P2, on SC and DO. **Test:** `test_configuration_rules`. **Comparator table:** `docs/plans/round3/M1_comparator_table.md` (sha256 `56518398…`) carries the ruled wording in the TFT's SC and DO cells, and the RNN-ED as point-only on all three. | **Done.** See notes 1–2. |
| **S4-3:** fp32 | All four Padrón points have `amp` = False (`_COMMON`); unchanged | Live configs | **Done** |
| **The extra change:** cached month lookup | `hx_data._month_of_day` builds and caches a day → month table (from pandas, over at least T + 400 days). `_clim_at` indexes it instead of converting every call. | **Identical values:** on the real cube axis (d0 = 2007-10-01, every hour to 2023-09-30, plus 30 days of out-of-range hours on each side, 141,006 hours, leap days included) the month equals the old pandas lookup. `_clim_at` returns identical arrays for 5 variables on random hours, out-of-range included. **Test:** `test_cached_month_lookup_equals_pandas` checks the months and the climatology against the old formula. | **Done:** identical values, no result changes |
| **The diff:** nothing else changed | Code: `train_hx.py` (the WY2023 rule and the `es_rows` dispatch), `padron.py` (the rule name, D-P8, the targets note), `sonde_r3_cv.py` (the `_cfg` refusal only), `hx_data.py` (the month cache only). Tests: cv, padron, review_fixes. Dependencies, data, external pins and the verify map unchanged. | Full diffs against the hash-verified entry-15 copies | **Nothing undeclared** |

**On entry 15's code, entry 16's tests fail as follows:**
- cv: `test_configuration_rules`;
- padron: `test_table_s2_and_schedules_are_the_papers` and `test_wy2023_validation_calendar`;
- review_fixes: `test_cached_month_lookup_equals_pandas`.

**Full suite on entry 16:** all **128** round-3 tests pass: templates 6, score 7, guard 18, ensemble 4, nets 9, cv 8, chronos 4, padron 22, mf2lstm 11, gbm 12, review_fixes 5, sensor_mask 15, loss_exact 7.

**Notes (Low, not blocking):**
1. **The comparator table's CRPS wording.** The table describes the CRPS comparison as "pooled per-site CRPS skill … worst case binding". The confirmatory statistic is the **median** per-site CRPS skill against each reference, worst case binding (§2.3). The pooled row-weighted skill enters only through the same-sign condition. Correct the wording.
2. **The table is not pinned.** `M1_comparator_table.md` is writable (664) and in no code-pin entry. It records a "declared before any result" choice (S4-2), so it should be made read-only and pinned, or stamped with the next entry.
