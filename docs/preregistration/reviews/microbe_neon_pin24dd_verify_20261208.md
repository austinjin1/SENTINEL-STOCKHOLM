# Verification: NEON pin `17109135a345`, in place of `24dd544db367` (candidate writer, frozen event climatology)

**Times, all from `date -u`:**
- the work started at 22:59:55Z (the diff of `24dd544db367`);
- the new pin was diffed at 23:05:49Z;
- the tests ran from 23:07:52Z to 23:24:18Z;
- the last check ran at 23:24:27Z.

This file's write time is its file-system time; no write time is claimed here.

**Reviewer:** the independent Claude agent that verified `fdc37cc47896` and `29a1496307bc`.

**Mode:** read-only.
- No file was edited except this one and the I-05 review, and no registry row was written.
- Nothing was fitted on real data. No NEON test-block row and no England label was read.
- Tests ran one at a time, at 4 threads, `nice -n 15`, `python -B`, with no pytest cache.

**Why this pin.**
- `17109135a345` (23:05:11Z) supersedes `24dd544db367` (22:58:02Z) and includes its candidate-writer change, so it is verified in its place, as the coordinator asked.
- `72095345c247` (23:04:37Z) was superseded before use. It differs from `17109135a345` only in `scripts/eval/events_microbe.py`, the 4-thread cap. It was not verified.

## Verdict: **PASS**

| Check | Result |
|---|---|
| The diff is as M3 states | **yes** (below) |
| No fit code changed, so the units' code ties hold | **yes**: every R2 module and `prefit_extra.py` hash identically in `29a1496307bc`, `24dd544db367`, `72095345c247` and `17109135a345` |
| The tests pass | **yes**: 75 + 5 passed. The four new event-maps tests fail on the previous code |
| The lead-approved climatology fix is in place | **yes** |

This pin verification passes. The I-05 review of the same pin (`microbe_neon_i05_review_20261208.md`) fails on separate items, I5-1 to I5-4 and I5-6. One of them concerns this fix's surroundings: the candidate does not emit the `event_maps` key that `score_events` reads (I5-2).

## The diff

- **`24dd544db367` against `29a1496307bc`:** only `scripts/eval/microbe_freeze_candidate_v2.py` (`80b96045…` → `62c21ede…`).
  - It adds `sentinel/models/microbe/seed_rule.py` and `prefit_plan_extra_v2.json` to the candidate's `artifacts`, which the guard verifies before the claim.
  - The pin script, the data pins and every other file are unchanged.
- **`17109135a345` against `24dd544db367`:**
  - **added:**
    - `docs/preregistration/events_microbe_protocol.md`;
    - `scripts/eval/events_microbe.py`;
    - `scripts/eval/microbe_event_maps.py`;
    - `sentinel/eval/events.py`;
    - `sentinel/events/microbe.py`;
    - `tests/test_microbe_event_maps.py`;
  - **changed:** `scripts/eval/microbe_final.py` (`score_events` only) and `scripts/eval/microbe_code_pin.py`;
  - **removed:** nothing. The data pins are unchanged.
- **The tree.** All 43 files equal the working tree at 23:05:49Z and at 23:24:27Z. It is still the latest NEON pin.

## The fix, piece by piece

- **`frozen_climatology`** (`sentinel/events/microbe.py`).
  - It runs `_clim_pipeline`, the very function of the per-fold climatology: standardised context features, C from {0.01, 0.1, 1, 10} by site-grouped inner CV on log loss.
  - It is fitted once on all development rows, with the development fill values. It stores the scaler, coefficients, intercept and C.
  - It keeps the per-fold fallback (constant prevalence without both classes).
  - `climatology_from_frozen` reproduces the fitted model's probabilities.
- **The frozen development prevalence.** It is stored beside the climatology.
- **`scripts/eval/microbe_event_maps.py`.**
  - It writes `microbe_event_maps.json` once (O_EXCL, then 0444).
  - It refuses a development event run whose model is not the candidate's M\*, or that lacks a required comparator.
  - It maps `tier0_best` to its concrete model only if their OOF columns are equal.
  - It carries, per event, the σ and Platt maps of M\* and the §5.1(a–c) comparators, the climatology and the prevalence.
  - **Not yet run.** The development event run of M\* (`events_dev_ens_ridge_v4clr+xgb_v4clr_lodo.json`) does not exist yet. The only one on disk is `xgb_v4clr`'s, of 2026-11-09. The candidate lists the maps as pending.
- **`score_events`.**
  - It adds the frozen L2-logistic (`event_climatology`) and the constant prevalence (`train_prevalence`) as paired comparators.
  - The L2-logistic is the BSS reference (`p_ref`).
  - It scores on the rows where the label and every probability are finite.
  - The detailed comparison with the development run is in the I-05 review §4.
- **The tests.** `tests/test_microbe_event_maps.py` has one test per step:
  - step 1: development rows only (every context row read is a development row; changing the holdout rows changes nothing);
  - step 2: the prevalence;
  - step 3: the maps file (write-once, 0444, the refusals);
  - step 4: the look scores both climatology comparators with the L2-logistic as BSS reference.

## The code ties of the units

- **Fit code is identical.** `prefit_look.FIT_MODULES + EXTRA_FIT_MODULES` hash identically in `29a1496307bc`, `24dd544db367`, `72095345c247` and `17109135a345`. A unit written under any of them ties to the same fit code, and R2 accepts it.
- **No unit has used the new pins yet.** At 23:07:42Z no unit recorded `24dd544db367`, `72095345c247` or `17109135a345`.
  - The supersession re-fit, started at 22:44:16Z, still records `29a1496307bc`. It had superseded 16 `P:timeout` units by then.
  - Later jobs will pick up the latest pin at their start.

## Tests (pin `17109135a345`)

- **Quick group: 75 passed**, exit 0 (23:07:52Z–23:11:10Z). It covered:
  - `test_microbe_event_maps.py` (4), `test_microbe_dev06_neon.py`, `test_microbe_prefit_look.py`, `test_microbe_prefit_extra.py`;
  - the guard tests `test_microbe_testlook.py` and `test_microbe_geo_look.py`;
  - `test_events.py`.
- **`test_microbe_ssb_scoring.py`: 5 passed**, exit 0 (23:11:41Z–23:24:18Z).
- **Fail-before** (23:11:29Z–23:11:35Z). This ran in a scratch tree with the previous `sentinel/events/microbe.py` (`e252cbc4…`, of 2026-11-09) and the previous `microbe_final.py` (`8a1a24d4…`), without the maps writer. All four event-maps tests fail:
  - `frozen_climatology` is missing;
  - the maps writer is missing.

Scratch: `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/p24/`.
