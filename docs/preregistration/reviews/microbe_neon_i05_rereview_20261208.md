# I-05 re-review: NEON pin `bc91f7f24588` (the fixes of I5-1 to I5-6 and the info items)

**Times, all from `date -u`:**
- the pre-fix snapshot of the tree (pin `17109135a345`) was taken at 23:26:05Z;
- the pin appeared at 23:35:51Z (registry), and its diff was read at 23:36:08Z;
- the body below was first written after `date -u` printed 23:52:14Z;
- the full ssb-file result was added later, at the line marked "added".

This file's final write time is its file-system time; no write time is claimed here.

**Reviewer:** the independent Claude agent that wrote `microbe_neon_i05_review_20261208.md`.

**Mode:** read-only.
- No file was edited except this one, and no registry row was written. Nothing was fitted.
- No NEON test-block row and no England label was read. One schema read (column names only) of `processed/microbe_wq/samples.parquet` was made.
- Tests ran one at a time, at 4 threads, `nice -n 15`, `python -B`, with no pytest cache.

## Verdict: **FAIL: I5-1 is not fixed, and the pin breaks the H-GEO family**

| Item | Verdict |
|---|---|
| I5-1 time-matched sensitivity in the single pass | **FAIL**: correct for H-M3; GEO crashes (below) |
| I5-2 `event_maps` key and the pre-claim check | **PASS** |
| I5-3 the development run's status, Holm and claims at test, both units | **PASS** |
| I5-4 the rev1 N-3 label text | **PASS**: the code is correct; the H-GEO summary row carrying it is lost to the I5-1 crash until that is fixed |
| I5-5 claims per look | **PASS** |
| I5-6 governing files listed and verified | **PASS** |
| Info items (docstring, GEO reserve recorded, missing artefacts refused) | **PASS** |
| Each fix has a test that fails before it | **yes**: all 9 new tests fail on the `17109135a345` code |
| No fit code changed; nothing else changed | **yes** |
| The pin's own tests pass | **no**: `test_microbe_ssb_scoring.py::test_i5_1_and_i5_4_the_single_pass_logs_the_time_match_sensitivity_and_the_label_text` fails on this pin |

The NEON freeze must wait for a pin that fixes Y-I1 below.

### Blocking

**Y-I1 (High; a regression this pin introduces). The GEO sensitivity call crashes, and takes the H-GEO decision row with it.**
- **Where:** `geo_look.score` (`geo_look.py:262`):
  ```
  sens = SR.time_match_sensitivity(S, P, mg["name"], {t: list(refs[t].values()) for t in res}, list(res))
  ```
- **Fault 1.** `refs` is reassigned inside the per-seed B4 loop above it (`refs = {role: {…}}`, the B4 comparators of the last target). The per-target dictionary built at the top is gone, so `refs[t]` raises `KeyError: 'ph'`.
  - The B4 block runs whenever per-seed predictions exist, so it runs in the real look.
- **Fault 2, hidden behind the first.** `time_match_sensitivity` reads the targets from `S[t]`. In `geo_look.score`, `S` is `processed/microbe_wq/samples.parquet`, whose 45 columns include `chem_match` and **none of the 8 GEO targets** (schema read, 23:37:24Z). The GEO labels arrive separately, as `labels`, from the protected file.
- **The effect.** This is shown by the failing test's sandbox registry, and the real look would behave the same.
  - The 8 per-target H-GEO rows are logged first.
  - The exception follows, so `hgeo_targets_passing`, the family's decision row, is never logged.
  - The look records `geo_family_not_scored`.
  - The labels cannot be read again after the pass, so the H-GEO decision would be lost for good. Before this pin, `geo_look.score` logged that row.
- **The failing test.** M3's own `test_i5_1_and_i5_4_…` fails on this pin: `assert set() == {'do_sat', …}`, so no GEO sensitivity row exists. Its sandbox registry shows `KeyError: 'ph'` at `geo_look.py:262`, with 8 per-target r² rows and 0 `hgeo_targets_passing` rows.
- **Fix.**
  1. Keep the per-target references under their own name (for example `refs_t`), and do not reuse `refs` in the B4 loop.
  2. Give `time_match_sensitivity` a frame that holds the GEO labels (`lab`) and `chem_match`, `domain_id` and `site_id` from `S`, aligned on the scored ids.
  3. Better still: compute every GEO record, the sensitivity included, before logging any GEO row, so that a late fault cannot leave a partial family.

  The existing E2E test then passes. Add a unit test that calls `geo_look.score` with a primary samples table lacking the GEO columns, as the real table does.

## The items

### I5-1: FAIL (H-M3 side correct; GEO side Y-I1)
- **H-M3** (`microbe_final.py`):
  - `GRAB = (log_tn, log_tp, log_doc, log_no3)`, the protocol's grab-chemistry targets (`microbe_protocol.md:44`). The four sonde targets are daily means, with no ±24 h fallback.
  - On both routes, `SR.time_match_sensitivity` repeats r², its CIs and the paired comparisons against each target's `pass_refs`, at the site and domain units, without the `chem_match == 'time'` rows. All `pass_refs` of the grab targets are frozen P models.
  - The results are logged as descriptive rows (`r2_sens_no_time_match`, split `M3/test/<route>/sens_no_time_match`) inside the single pass, and put in the summary.
- **GEO:** Y-I1.
- **Tests.** `test_i5_1_the_sensitivity_drops_only_the_time_matched_rows` passes, and fails before the fix. The E2E test fails on this pin (Y-I1).

### I5-2: PASS
- **The candidate.** It always lists `microbe_event_maps.json` and emits `"event_maps"` (`look_keys`).
- **The pre-claim check.** `microbe_final.check_event_maps` runs before the claim, beside `verify_artifacts` and `verify_governing`. It refuses:
  - a freeze without `event_maps`;
  - a maps file missing or different from its artefact pin;
  - an event without M\*'s map;
  - a model that is not a frozen prediction;
  - a missing climatology or prevalence.
- **After the seal,** a failure is logged as "FAILED after the seal (pre-claim checks passed)", not as "not run".
- **Tests.** `test_i5_2_the_event_maps_are_checked_before_the_claim` and `test_i5_2_and_i5_4_the_candidate_names_the_event_maps_and_the_label_text`. Both fail before the fix.

### I5-3: PASS
- **One code path.** `ME.event_status` and `ME.holm_and_claims` are the development run's former inline steps, moved unchanged:
  - status from `power_flag`;
  - Holm per comparator and unit, across the inferential events;
  - a claim only with both units Holm-rejected and ΔBrier < 0.

  `events_microbe.py` and `score_events` both call them.
- **`score_events` now:**
  - scores every method at both units;
  - logs per event (M\*'s Brier, AUPRC and BSS at both units) and per comparator (ΔBrier and ΔAUPRC with `holm_reject` at both units, and the claim);
  - logs under the look's own experiment;
  - returns the full record into `SCORED.json`.
- **Still matching, as in the I-05 review:** the comparators, the |slope| > 20 rule and the L2-logistic BSS reference.
- **Test.** `test_i5_3_the_look_takes_the_development_runs_status_holm_and_claim_steps`. It fails before the fix, and checks agreement with `ME.holm_and_claims`.

### I5-4: PASS (code)
- **The text.** `testlook.LABEL_TEXT` equals rev1 N-3 verbatim (checked against the ruling text).
- **Where it appears:**
  - the H-M3 per-target rows, `hm3_targets_passing`, `hm3_label_eligible`, the sensitivity rows and the summary;
  - the H-GEO per-target rows and `hgeo_targets_passing` (lost to Y-I1 until it is fixed);
  - every event row;
  - the candidate (`label_text`).

### I5-5: PASS
- **The rule.** `claim` refuses only rows of the claimed look (`LOOK_EXPERIMENTS`, legacy names included), and refuses while another look is claimed and neither scored nor aborted. Event rows are now logged under the look.
- **Tests.**
  - `M3/test_b` can be claimed after `M3/test` is scored, not while it is open.
  - A second claim of either look is refused.
  - A legacy row blocks its own look only.

  Both tests fail before the fix.

### I5-6: PASS
- **`GOVERNING`** adds deviations 03, 04 and 05, the 03 and 04 rulings, and the original no-TabPFN ruling. `stamp_rows` adds their rows; I checked `ab77d61a2861`, `31f52418ff46`, `59f169e2047d` and `e84863dd805e` in the registry.
- **A missing governing file** stops the writer.
- **Before the claim,** `testlook.verify_governing` re-hashes every governing file, and refuses a change, a missing file or an empty list.
- **Tests:** two, both failing before the fix.

### Info items: PASS
- The `geo_look.py` docstring is corrected.
- The GEO reserve route is recorded as descriptive and not predicted, in the summary row and the returned record.
- `collect_artifacts` refuses a listed artefact that does not exist (tested).
- **Consequence:** the candidate cannot be written until `microbe_event_maps.json` exists. That is the strict and correct order.

## The pin

- **`bc91f7f24588`** (`microbe_round3/code_pin`, 23:35:51Z):
  - 45 files, equal to the working tree at 23:36:08Z;
  - data pins unchanged; every R2 and extra-fit module unchanged.
- **Against `17109135a345`:**
  - **added:** `tests/test_microbe_i05.py`, and `tests/test_microbe_testlook.py` (now pinned);
  - **changed:**
    - `testlook.py`, `microbe_final.py`, `geo_look.py`, `seed_rule.py`;
    - `sentinel/events/microbe.py`, `events_microbe.py`;
    - the candidate writer, the pin script;
    - `tests/test_microbe_event_maps.py`, `tests/test_microbe_ssb_scoring.py`.
- **Every hunk** belongs to I5-1 to I5-6, the info items or the pin row's fields. I read them against my snapshot of the pre-fix tree, which I checked against `17109135a345`'s hashes.
- **`seed_rule.py`** only adds `time_match_sensitivity`.

## Tests

- **`tests/test_microbe_i05.py`: 8 passed** (23:37–23:40Z, with the E2E test below).
- **The E2E test `test_i5_1_and_i5_4_…`: FAILED** on this pin (Y-I1).
- **Quick NEON group: 76 passed**, exit 0 (23:43:25Z–23:48:47Z). It covered:
  - `test_microbe_event_maps.py`, `test_microbe_dev06_neon.py`, `test_microbe_prefit_look.py`, `test_microbe_prefit_extra.py`;
  - `test_microbe_testlook.py`, `test_microbe_geo_look.py`, `test_events.py`.
- **Fail-before** (the pre-fix tree with the new tests; 23:42:02Z–23:43:17Z): all 9 new tests fail.
- **Full `test_microbe_ssb_scoring.py`:** SSB_FULL (added).

Scratch: `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/i05re/` and the snapshot `…/scratchpad/i05base/`.
