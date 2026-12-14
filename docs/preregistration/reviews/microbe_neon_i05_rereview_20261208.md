# I-05 re-review: NEON pin `8f8499946f6a` (the fixes of I5-1 to I5-6 and the info items), after `bc91f7f24588` failed

**Times, all from `date -u`, or from registry and file times where stated:**
- the pre-fix snapshot (pin `17109135a345`) was taken at 23:26:05Z;
- `bc91f7f24588` appeared at 23:35:51Z (registry) and was diffed at 23:36:08Z;
- `8f8499946f6a` appeared at 00:03:20Z (registry) and was diffed at 00:07:00Z;
- the last check ran at 00:34:44Z;
- this file was rewritten after `date -u` printed 00:34:52Z.

This file's write time is its file-system time; no write time is claimed here.

**Reviewer:** the independent Claude agent that wrote `microbe_neon_i05_review_20261208.md`.

**Mode:** read-only.
- No file was edited except this one, and no registry row was written. Nothing was fitted.
- No NEON test-block row and no England label was read. One schema read (column names only) of `processed/microbe_wq/samples.parquet` was made.
- Tests ran one at a time, at 4 threads, `nice -n 15`, `python -B`, with no pytest cache.

## Verdict on `8f8499946f6a`: **PASS**, every item

| Item | Verdict |
|---|---|
| I5-1 time-matched sensitivity in the single pass (H-M3 and GEO) | **PASS** |
| I5-2 `event_maps` key and the pre-claim check | **PASS** |
| I5-3 the development run's status, Holm and claims at test, both units | **PASS** |
| I5-4 the rev1 N-3 label text | **PASS** |
| I5-5 claims per look | **PASS** |
| I5-6 governing files listed and verified | **PASS** |
| Info items | **PASS** |
| Each fix has a test that fails before it | **yes** |
| No fit code changed; nothing else changed | **yes** |
| Every NEON test passes on the pin | **yes**: 90 passed |

The I-05 pending item of the candidate is met from my side. The candidate itself cannot be written yet: the event maps, and so the M\* development event run, must exist first (the strict order of the info fix).

## What happened in between: `bc91f7f24588` FAILED (Y-I1), and `8f8499946f6a` fixes it

**Y-I1 (High; a regression `bc91f7f24588` introduced).** In `geo_look.score`, the new GEO sensitivity call crashed after the 8 per-target H-GEO rows were logged. So the H-GEO decision row, `hgeo_targets_passing`, was never logged, and the family was recorded as `geo_family_not_scored`. In the real look the labels could not be read again, so the decision would have been lost for good. There were two faults:
1. **The name `refs`** was reassigned inside the per-seed B4 loop, which made `refs[t]` raise `KeyError: 'ph'`.
2. **`time_match_sensitivity` read the targets from `S[t]`.** But `S` is `processed/microbe_wq/samples.parquet`, whose 45 columns include `chem_match` and none of the 8 GEO targets (schema read, 23:37:24Z). The GEO labels come separately, from the protected file.

**Evidence on `bc91f7f24588`.**
- **The run with only its files** (`test_microbe_i05.py` plus the I5-1 end-to-end test, 23:37:53Z–23:40:50Z from its log's `date` lines): `test_i5_1_and_i5_4_…` FAILED, with `set()`: no GEO sensitivity row.
- **Its sandbox registry** holds `KeyError: 'ph'` at `geo_look.py:262`, 8 per-target GEO r² rows and 0 `hgeo_targets_passing` rows.
- **The later full-file run** (23:48:57Z–00:06:29Z): 2 failed, including the existing test `test_label_eligibility_needs_the_baseline_win_and_excludes_the_descriptive_targets` (`IndexError`: no `hgeo_targets_passing` row). That test had passed on `17109135a345`.
  - That run imported `bc91f7f24588`'s `geo_look.py` and the next pin's `seed_rule.py`, which changed at 23:42:56Z (file time). The crash is in `geo_look.py`, so the failure belongs to `bc91f7f24588`.

**The fix in `8f8499946f6a`** (only `geo_look.py` and `seed_rule.py` changed against `bc91f7f24588`):
- `geo_look.score` rebuilds the per-target roles (`roles = refs_by_target(mg, choice)`) instead of reusing `refs`.
- It passes the GEO labels: `time_match_sensitivity(..., labels=lab)`. The function now reads the targets from `labels` when given, and keeps `chem_match`, the domain and the site from `S`.
- Both end-to-end tests that failed on `bc91f7f24588` pass on `8f8499946f6a`. Those failures are the fix's fail-before.

## The items on `8f8499946f6a`

### I5-1: PASS
- **H-M3** (`microbe_final.score`).
  - `GRAB = (log_tn, log_tp, log_doc, log_no3)`, the protocol's grab-chemistry targets (`microbe_protocol.md:44`). The sonde targets are daily means, with no ±24 h fallback.
  - On both routes, `SR.time_match_sensitivity` repeats r², its CIs and the paired comparisons against each target's `pass_refs`, at both units, without the `chem_match == 'time'` rows.
  - All `pass_refs` of the grab targets are frozen P models.
- **GEO** (`geo_look.score`). It does the same per GEO target, with each target's two role references and the protected labels.
- **Both** are logged as descriptive rows (`r2_sens_no_time_match`) inside the single pass, and are put in the summary.
- **Tests.**
  - `test_i5_1_the_sensitivity_drops_only_the_time_matched_rows` fails before the fix.
  - `test_i5_1_and_i5_4_the_single_pass_logs_the_time_match_sensitivity_and_the_label_text` (E2E) checks both routes' grab targets and all 8 GEO targets. It fails on `17109135a345` and on `bc91f7f24588`.

### I5-2: PASS
- **The candidate.** It always lists `microbe_event_maps.json` and emits `"event_maps"`.
- **The pre-claim check.** `check_event_maps` runs before the claim, with `verify_artifacts` and `verify_governing`. It refuses:
  - a freeze without the key;
  - a maps file missing or different from its artefact pin;
  - an event without M\*'s map;
  - a model that is not a frozen prediction;
  - a missing climatology or prevalence.
- **After the seal,** a failure is logged as "FAILED after the seal (pre-claim checks passed)".
- **Tests:** two, both failing before the fix.

### I5-3: PASS
- **One code path.** `ME.event_status` and `ME.holm_and_claims` are the development run's former inline steps, moved unchanged:
  - status from `power_flag`;
  - Holm per comparator and unit, across the inferential events;
  - a claim only with both units Holm-rejected and ΔBrier < 0.

  `events_microbe.py` and `score_events` both call them.
- **`score_events`:**
  - scores every method at both units;
  - logs per event and per comparator, with both units' ΔBrier, ΔAUPRC and `holm_reject`, and the claim;
  - logs under the look's experiment;
  - returns the full record into `SCORED.json`.
- **Still matching:** the comparators, the |slope| > 20 rule and the L2-logistic BSS reference.
- **Test:** `test_i5_3_…`. It fails before the fix, and checks agreement with `ME.holm_and_claims`.

### I5-4: PASS
- **The text.** `testlook.LABEL_TEXT` equals rev1 N-3 verbatim (checked against the ruling).
- **Where it appears:**
  - every H-M3 label row and its summary;
  - the sensitivity rows;
  - every H-GEO row, `hgeo_targets_passing` included (now logged again);
  - every event row;
  - the candidate's `label_text`.
- **Tests:** the I5-2/I5-4 candidate test and the E2E test.

### I5-5: PASS
- **The rule.** `claim` refuses only the claimed look's rows (`LOOK_EXPERIMENTS`, legacy names included), and refuses while another look is claimed and neither scored nor aborted.
- **Tests.**
  - `M3/test_b` can be claimed after `M3/test` is scored, not while it is open.
  - A second claim of either look is refused.
  - A legacy row blocks its own look only.

  Both tests fail before the fix.

### I5-6: PASS
- **`GOVERNING`** adds deviations 03, 04 and 05, the 03 and 04 rulings, and the original no-TabPFN ruling. Their stamp rows are added: `ab77d61a2861`, `31f52418ff46`, `59f169e2047d` and `e84863dd805e` (checked in the registry).
- **A missing governing file** stops the writer.
- **Before the claim,** `testlook.verify_governing` re-hashes every governing file.
- **Tests:** two, both failing before the fix.

### Info items: PASS
- The `geo_look.py` docstring is corrected.
- The GEO reserve route is recorded as descriptive and not predicted.
- `collect_artifacts` refuses a listed artefact that does not exist (tested).

## The pin

- **`8f8499946f6a`** (`microbe_round3/code_pin`, 00:03:20Z):
  - 45 files, equal to the working tree at 00:07:00Z and at 00:34:44Z;
  - the latest NEON pin;
  - data pins unchanged; every R2 and extra-fit module unchanged.
- **Against `17109135a345`:**
  - **added:** `tests/test_microbe_i05.py`, and `tests/test_microbe_testlook.py` (now pinned);
  - **changed:**
    - `testlook.py`, `microbe_final.py`, `geo_look.py`, `seed_rule.py`;
    - `sentinel/events/microbe.py`, `events_microbe.py`;
    - the candidate writer, the pin script;
    - `tests/test_microbe_event_maps.py`, `tests/test_microbe_ssb_scoring.py`.
- **Every hunk** belongs to I5-1 to I5-6, the info items, Y-I1's fix or the pin row's fields. I read them against my snapshot of the pre-fix tree, which I checked against `17109135a345`'s hashes.
- **The row's provenance (Info).** The `8f8499946f6a` row carries the same `fixes` and `supersedes` text as `bc91f7f24588`. Its `supersedes` ("17109135a345; 24dd544db367; 29a1496307bc; fdc37cc47896") does not name `bc91f7f24588`. Name it at the next pin.

## Tests on `8f8499946f6a` (90 passed, 0 failed)

| Files | Passed | Time | Exit |
|---|---|---|---|
| `test_microbe_i05.py`, `test_microbe_geo_look.py`, `test_microbe_testlook.py`, `test_microbe_event_maps.py` | 27 | 00:07:28Z–00:11:20Z | 0 |
| `test_microbe_ssb_scoring.py` (full; includes the two E2E tests that failed on `bc91f7f24588`) | 6 | 00:11:27Z–00:32:14Z | 0 |
| `test_microbe_dev06_neon.py`, `test_microbe_prefit_look.py`, `test_microbe_prefit_extra.py`, `test_events.py` | 57 | 00:32:27Z–00:34:41Z | 0 |

**Fail-before** (the pre-fix tree with the new tests; 23:42:02Z–23:43:17Z): all 9 new tests fail. Y-I1's fix has its fail-before in the two E2E failures on `bc91f7f24588`.

## Notes (non-blocking)

- **R-1 (Low). GEO rows are still logged before the sensitivity is computed.**
  - `geo_look.score` logs the 8 per-target rows, then computes the sensitivity, then logs the decision row.
  - It now works, but any later fault would again leave a partial family.
  - Computing every GEO record before logging any row would make the family atomic.
- **R-2 (Info). The candidate's order.** The candidate writer now refuses until `microbe_event_maps.json` exists. That needs the M\* development event run, and then the maps writer, before the candidate.

Scratch: `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/i05re/` and the snapshot `…/scratchpad/i05base/`.
