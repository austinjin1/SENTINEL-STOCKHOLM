# M3 SENTINEL-Microbe, England: verify of code pin `82c9d633ba4f` (the shared testlook.py, N-6, Z-1 to Z-6)

- **Reviewer:** independent and read-only.
  - Nothing was edited except this file.
  - No registry row was written and nothing was fitted.
  - No England or NEON test-block label was read.
- **Pin under review:** `82c9d633ba4f` (`microbe_round3/code_pin_ea`), registered 2026-12-09T04:53:43Z, 61 files.
- **Compared with:** `889ac6dba6e1`, through my copy of it (all 60 files hash-checked equal at 03:38:46Z).
  - 59 of those files came from the tree. The tree's `testlook.py` had already moved on, so its 889ac6dba6e1 version came from my earlier hash-checked snapshot.
- **Times:** every time below comes from `date -u` output or from `stat`. This file's write time is its file-system modification time.

## Verdict: PASS

| Check | Result |
|---|---|
| The testlook dependency | PASS: re-pinned at the NEON `0d9282d717af` version. Of the testlook names England uses, only `_excl_write` changed, and `_utc` is new. |
| N-6 in `testlook_ea.py` | PASS |
| Z-1 to Z-6, each with a test that fails before the fix | PASS. Z-1, Z-4, Z-5 and Z-6 fail on `889ac6dba6e1`. Z-2 and Z-3 cover code that was already right, so they pass there by design; my mutations PD8 and RN2 make them fail. |
| I-08's two files unchanged | PASS |
| Nothing else changed; tree = pin; suite passes | PASS: 131 passed |

## Pin and tree

**Supersession.** `extra.supersedes` reads `889ac6dba6e1; 962f5f4cc605; 7fd106a8af3b`. It is the only England pin after `889ac6dba6e1` (checked at 05:11:16Z).

**Changes against `889ac6dba6e1`.**
- **Added:** `docs/preregistration/microbe_round3_deviations_06_lead_rulings.md` (Z-6).
- **Changed code:**

  | File | Lines added | Lines removed | Why |
  |---|---|---|---|
  | `sentinel/models/microbe/testlook.py` | 169 | 8 | the NEON I-05, R-1 and N-4/N-6 changes |
  | `sentinel/models/microbe/testlook_ea.py` | 4 | 5 | N-6 |
  | `scripts/eval/microbe_ea_final.py` | 4 | 3 | Z-1, Z-5 |
  | `sentinel/models/microbe_ea/models.py` | 3 | 68 | Z-4 |
  | `scripts/eval/microbe_ea_code_pin.py` | 9 | 5 | Z-6, plus strings |

- **Changed tests:** `test_microbe_ea_final.py` (+59/−4), `test_microbe_ea_models.py` (+9/−2), `test_microbe_ea_testlook.py` (+28).
- **Data pins:** unchanged. `ea_biofilm` is null in both pins; the England tables are not built yet.

**Tree.**
- All 61 files equal the pin at 04:54:11Z and at 05:11:16Z.
- Every test below ran on my copy of the pin, taken at 04:54:27Z with all 61 files hash-checked.
- The NEON pin `0d9282d717af` still matches all 45 of its files at 05:11:16Z.

## 1. The testlook dependency

- **Re-pinned at the NEON version.** `testlook.py` is pinned at `798479180d8c…`, which is the version in NEON pin `0d9282d717af`.
- **Only `_excl_write` changed among the names England uses.** I compared the top-level definitions in the two England pins' copies of `testlook.py`. England uses these names: `content_pin`, `load_freeze`, `import_closure`, `NOT_FREEZE_MARKERS`, `ProtectedDataError`, `_registry_rows`, `sha_file`, `verify_artifacts`, `verify_data_pins` and `WORKSTREAM`. All of them are byte-identical, as are `FROZEN_GLOBS`, `ENTRY_POINTS` and `scoring_code_sha256`.
- **What changed and what was added.**
  - `_excl_write` now serialises the record before it creates the file. That is strictly safer: an unserialisable record no longer leaves a half-written write-once file.
  - `_utc` is new; England uses it for N-6.
  - Nothing was removed.
- **Nothing ran under the stale pin.** `889ac6dba6e1` stopped matching at 23:35:51Z. Since then:
  - the registry holds no England row other than code pins;
  - there is no England pre-fit (`runs/microbe/ea_prefit` does not exist).
- **Any England candidate must be regenerated under this pin.** `testlook.py` is in the England scoring-code closure, because `testlook_ea.py` imports it at module level.

## 2. N-6 in `testlook_ea.py`

- `claimed`, `aborted`, `saved` and `scored` are now written with `TL._utc()`, which gives UTC with an offset.
- `import time` is gone, and no use of `time.` remains.
- Two new tests cover this. Both fail on `889ac6dba6e1`, which records naive local time: offset `None`, and `2026-12-08 23:56:01` for 04:56:01Z.

## 3. Z-1 to Z-6

| Item | The change | Its test | On `889ac6dba6e1` |
|---|---|---|---|
| Z-1 | `score_failed` puts `label_text` on the `look_not_scored` row | `test_z1_…` | FAILS (`KeyError: 'label_text'`) |
| Z-2 | test only: the prediction script's own TabPFN refusal, for a TabPFN name in the ids, in a manifest unit, and for a GPU unit | `test_z2_…` (3 cases) | passes by design: the refusal was already there. All 3 FAIL under my PD8, which removes the refusal (04:56:24–04:56:27Z). |
| Z-3 | test only: the X-1 count test gains a `-inf` cell on a log10 head, which must count as labelled | `test_x1_a_cell_counts…` | passes by design: counting was already right. FAILS under my RN2, which calls `count_cells` without the head (04:56:10–04:56:17Z). |
| Z-4 | the dead TabPFN code is removed from `models.py` (`TabPFNState`, `_tabpfn_X`, `fit_tabpfn`, `tabpfn_features`, `predict_tabpfn`); `predict_any` now refuses a TabPFN state by its name before any type check | `test_z4_…` and the updated `test_dev06_tabpfn_is_refused_everywhere` | both FAIL: `fit_tabpfn` still exists, and the old code raises `TypeError: unknown state type` instead of the TabPFN refusal |
| Z-5 | the driver docstring now says TabPFN is used nowhere | `test_z5_…` | FAILS |
| Z-6 | the deviations 06 rulings file is in the England pin's file list (sha256 `da7d46ca…`, equal to the lead stamp row `591811d53920` and to the NEON pins) | `test_z6_…` | FAILS |

- **Z-4 leaves nothing behind.** Nothing else in the repository references the removed names. The only hits are the Z-4 test itself and litev2's own, unrelated `fit_predict_tabpfn`. `tabpfn_pin.py` stays, as deviations 05 §4 allows.
- **Z-4 changes an England fit module, but nothing is invalidated.** `models.py` is in `microbe_ea_final.FIT_MODULES`. A unit fitted under an earlier England pin would therefore now fail the E6 code ties. No such unit exists, so nothing is invalidated. The England pre-fit must run under `82c9d633ba4f` or later, which matches the lead's rule in E73.

## 4. I-08's two files

Both files are pinned in `82c9d633ba4f` and on disk at the hashes in the lead's approval:
- `scripts/data/microbe_ea_counts_only.py`: `feecbc87184e30c9…`
- `sentinel/models/microbe_ea/counts.py`: `72e0e7f4139634af…`

The Z-3 change is to a test only. The count-only run has not happened yet: there is no `microbe_ea_counts.json` and no `counts_only` row.

## 5. Tests

| Run | Code | Tests | Result | Time (UTC) |
|---|---|---|---|---|
| Fail-before: the 11 new or changed England tests | `889ac6dba6e1` with the new test files | 11 | **7 FAIL** (N-6 ×2, Z-1, Z-4, Z-5, Z-6, the dev06 refusal); **4 pass by design** (Z-2 ×3, Z-3) | 04:55:58–04:56:01 |
| Mutations on a scratch copy of `82c9d633ba4f` (restored and hash-checked after) | PD8, then RN2 | 4 | **Z-2 ×3 FAIL** under PD8; **Z-3 FAILS** under RN2 | 04:56:10–04:56:27 |
| The full England suite (12 files) plus NEON `test_microbe_testlook.py` | `82c9d633ba4f` | 131 | **131 passed**, exit 0 | 04:56:37–05:11:08 |

M3 reported 119 England tests passing (E73), which matches the England part of my run.

## Notes (non-blocking; for the England freeze)

- **E-1 (Low). The England look has no N-4 step.**
  - `microbe_ea_final.main` neither preloads the scoring closure nor re-checks the hash before `score`.
  - England has no rescore path: `score_failed` marks the look scored. A re-check that refused after the seal would therefore itself lose the look.
  - The right shape for England is the preload at the start, before `load_freeze`, together with the edit hold. A re-check before scoring should record its result rather than refuse.
- **E-2 (Info). The R-1 pattern is not in England.**
  - `log_rows` writes one row at a time, with no pre-check like `log_family`.
  - I found no value that can be non-finite there:
    - rho rows fall back to `rho_not_estimable`, with `n` as the value;
    - the TON label is a bool;
    - the summary rows are counts or 1.0.
  - So this is hygiene only.
- **E-3 (Info). England's `mark_scored` has no fallback like NEON's.**
  - With the new `_excl_write`, an unserialisable summary now raises before `SCORED.json` exists, leaving the look unmarked.
  - The England summaries are small dicts of strings and counts, so this is hygiene only.

## Scratch

Everything is under `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/`:
- **Copies of the code:** `eabase/` (`889ac6dba6e1`), `eanew/` (`82c9d633ba4f`), `eafb/` (the old code with the new tests) and `eamut/` (the mutation copy, restored).
- **Diffs and logs:** `eav/` (`diff_82c9d633ba4f/`, `suite_82c9.log`).
