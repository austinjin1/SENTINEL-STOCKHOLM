# M3 SENTINEL-Microbe, NEON: N-4/N-6 verify of code pin `0d9282d717af`

- **Reviewer:** independent and read-only.
  - Nothing was edited except this file.
  - No registry row was written and nothing was fitted.
  - No NEON test-block or England label was read.
- **Pin under review:** `0d9282d717af` (`microbe_round3/code_pin`), registered 2026-12-09T04:32:04Z, 45 files.
- **Compared with:** `2c07deed365e` (stamped `d21c5c54e61a`), through my copy of it.
  - The copy's 45 files were hash-checked equal to that pin at 01:50:52Z.
- **Times:** every time below comes from `date -u` output or from `stat`. This file's write time is its file-system modification time.

## Verdict: PASS

| Check | Result |
|---|---|
| All 41 scoring modules are imported before the hash check and the claim; no TabPFN, no torch | PASS. One harmless side effect, see Note A. |
| The scoring-code hash is re-checked immediately before scoring, on the claim path and the rescore path | PASS |
| The claim, seal, scored and abort records use UTC with an offset | PASS |
| The 5 new testlook tests fail on `2c07deed365e` | PASS: all 5 fail. Mutations show that the order and UTC tests catch real faults. |
| Fit modules unchanged | PASS |
| Nothing else changed; tree = pin; suites pass | PASS: 103 passed |
| Rehearsal script: R-a and R-b; it stays sha-logged and unpinned | Both are in place. Logging its sha256 is enough. |

## Pin and tree

**Supersession.** `extra.supersedes` reads: `2c07deed365e; 8f8499946f6a (not for the look); bc91f7f24588 (FAILED: the GEO scorer crash; never for the look); 1aee8a9083b4 (unreviewed stopgap); 17109135a345; 24dd544db367; 29a1496307bc; fdc37cc47896`.
- It is the only NEON pin after `2c07deed365e` (checked at 04:53:0xZ).

**Changed files.** Against `2c07deed365e`, no file was added or removed. Four files changed:

| File | Lines added | Lines removed |
|---|---|---|
| `sentinel/models/microbe/testlook.py` | 41 | 5 |
| `scripts/eval/microbe_final.py` | 2 | 0 |
| `scripts/eval/microbe_code_pin.py` (strings only) | 10 | 14 |
| `tests/test_microbe_testlook.py` | 103 | 0 |

**Unchanged:**
- **Fit modules:** `FIT_MODULES + EXTRA_FIT_MODULES`, 11 files.
- **Data pins:** `data_content_sha256`.
- **Event-run code:** `scripts/eval/events_microbe.py`, `sentinel/events/microbe.py` and `sentinel/eval/events.py`.
- **Maps writer:** `scripts/eval/microbe_event_maps.py`.
- **Also:** `geo_look.py` and `seed_rule.py`.

**Tree.** All 45 files equal the pin at 04:32:16Z and again at 04:53:0xZ. Every test below ran on my copy of the pin. That copy was taken at 04:32:25Z and all 45 files were hash-checked equal to the pin.

**The candidate.** This pin changes the scoring-code hash, because `testlook.py` is in the 43-file closure. The candidate must therefore be regenerated after this pin; M3's log says the same (E72).

## The checks

### 1. Preload before the hash check and the claim

**Where.** `microbe_final.main` now calls `TL.preload_scoring_modules()` first, ahead of everything that follows it:
- `TL.load_freeze()`, which holds the hash check;
- the pre-claim checks;
- the claim.

`preload_scoring_modules` imports by name every `sentinel/*.py` module of `import_closure()`.

**My probe in a clean interpreter** (`n4v/n4probe.py`, 04:33:04–04:33:09Z):
- The closure has 43 files: 41 `sentinel` modules plus the two entry scripts `scripts/eval/microbe_final.py` and `scripts/eval/events_microbe.py`.
- All 41 modules were loaded after the preload, every one from the tree under test; 35 of them were loaded by the preload itself.
- `torch` was not loaded, and the TabPFN library (`tabpfn`) was not loaded.
- Neither entry script needs a preload. `microbe_final.py` is the running script. `events_microbe.py` is never loaded by the look; it is the development event-run script.

### 2. Hash re-check immediately before scoring

`TL.recheck_scoring_code(fr)` sits on the line before `summary = score(fr, a.look)`, after the claim/rescore block, so it runs on both paths.
- It compares `scoring_code_sha256()` with the freeze's value.
- On a mismatch it raises `ProtectedDataError`. No scoring row exists at that point.
- Once the files are restored, `--rescore-from-saved` can score the sealed look.

### 3. UTC with an offset

`TL._utc()` returns `datetime.now(timezone.utc).isoformat(timespec="seconds")`, for example `...+00:00`. Four records use it:
- `claimed` (`TEST_LOOK.json`);
- `saved` (`PREDICTIONS_SAVED.json`);
- `scored` (`SCORED.json`);
- `aborted` (`ABORTED.json`).

`import time` was removed from testlook, and no use of `time.` remains, so no call is left that would raise.

### 4. Tests

| Run | Code | Tests | Result | Time (UTC) |
|---|---|---|---|---|
| The 5 new tests (`-k "n4 or n6"`) | `2c07deed365e` with the new test file | 5 | **5 failed** | 04:34:15–04:34:18 |
| Mutation probes on a scratch copy of `0d9282d717af` (restored and hash-checked after) | `0d9282d717af` with one fault each | 5 | **every fault caught** | 04:34:35–04:35:19 |
| testlook, i05, geo_look, event_maps, dev06_neon, prefit_look, prefit_extra, `test_events`, plus two end-to-end ssb tests (`test_label_eligibility…`, `test_r1_probe_a…`) | `0d9282d717af` | 103 | **103 passed**, exit 0 | 04:35:32–04:52:52 |

**Why the 5 tests fail on `2c07deed365e`:**
- Four fail because `preload_scoring_modules` and `recheck_scoring_code` do not exist yet:
  - the preload test (in its subprocess);
  - the recheck test;
  - the main-order test, run once on the claim path and once on the rescore path.
- The UTC test fails on substance: the old code records naive local time (`2026-12-08 23:34:17` for 04:34:17Z).

**Mutation probes.** The main-order tests fail first on a missing attribute on the old code, so I checked that they also fail on real faults. I applied one fault at a time to a scratch copy of `0d9282d717af`:

| Fault | Caught by |
|---|---|
| M1: the re-check removed | `test_n4_main_preloads_…` |
| M2: the preload moved after `load_freeze` | `test_n4_main_preloads_…` |
| M3: the re-check moved before the claim | `test_n4_main_preloads_…` |
| M4: the abort record back to naive local time | `test_n6_state_files_…` |
| M5: the preload skipping `sentinel/eval/` | `test_n4_the_preload_imports_…` |

M3 reported 76 passed on its scratch copy, with the full ssb file (E72).

### 5. Rehearsal script (`scripts/eval/microbe_look_rehearsal.py`): unpinned and sha-logged

**State.** sha256 `6bb7dd6128afc0a474ed721685d77761951549c09f412c89c9156efab19dab45`, 384 lines, written at 03:37:21Z and unchanged at 04:53:0xZ. My copy is at `r1v/microbe_look_rehearsal_0337.py`.

**R-a: content checks (`content_checks`).** A scenario fails unless all of these hold:
- **R² rows:** exactly one `r2` row for each route and target with at least 10 labels in the scenario's own tables, and for each GEO target with at least 10 labels.
- **Empty everywhere:** `targets_not_logged` (both families) and `sensitivity_failed` (both families).
- **Exact status lists:** H-M3's and GEO's `sensitivity_not_estimable` hold exactly the edited route|target (empty in `base`).
- **Sensitivity rows:** a sensitivity row exists for every other grab or GEO target.
- **Events:** `rows_not_logged` holds exactly the Brier and ΔBrier rows of the events on the emptied target (empty in `base`). `events_claims` covers every event in the maps, and every other event's rows are present.
- **Loud refusal:** the two sparse scenarios stop with `SystemExit` if no target has 30 labels.

**R-b: the code that ran.**
- `preload_scoring_modules()` runs first.
- `load_record` refuses a record that has no `scoring_code_sha256`.
- `scoring_code_sha256()` is taken at the start and must equal the candidate's.
- `recheck_scoring_code(fr)` runs before each scenario's `score`, as the look does.
- The hash is taken again at the end; if it changed, every scenario fails.
- The script copies itself into the work folder.
- Every result row carries the script's sha256 and both code hashes.

R-a and R-b are what I asked for. With them, logging the script's sha256 is enough; it does not need pinning.

The script now calls the N-4 functions, so it can run only under this pin or later, after the candidate has been regenerated.

## Notes (non-blocking)

- **A (Info). The preload imports a chemtox TabPFN wrapper, not TabPFN.**
  - `sentinel.models.chemtox.tabpfn_model` is in the closure, with chemtox's `__init__`, `evaluate` and `features`. It gets there through function-level imports in TabPFN branches of two fit modules: `baselines.py:291` and `v4mr.py:385`. Under the no-TabPFN ruling, no frozen model reaches those branches.
  - Before this pin the look never imported that module; the preload now does.
  - Importing it runs its shim: it adds `sklearn.utils.validation._is_pandas_df`, which scikit-learn 1.9.1 lacks. It imports neither `tabpfn` nor `torch`.
  - The added name is read by nothing in the scoring stack. scikit-learn no longer uses it; xgboost uses a function of its own with the same name (`xgboost/compat.py:201`); pandas, scipy and numpy do not mention it. So the shim changes no computation.
  - M3's test checks only top-level `tabpfn` and `torch`, which is correct for the ruling.
  - Removing those branches would change two fit modules, so I do not suggest it.
- **B (Info). The hash is taken after the import.** A closure file that differed when imported, and was restored before `load_freeze` hashed it, would pass the check. The look-window edit hold you are announcing closes this.
- **C (Info). The England look has no N-4 step** (`testlook_ea.py`). I will raise this in the England verify.

## Scratch

Everything is under `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/`:
- **Copies of the code:** `n4new/` (`0d9282d717af`), `n4fb/` (`2c07deed365e` with the new tests) and `n4mut/` (the mutation copy, restored).
- **Probes, diffs and logs:** `n4v/` (`n4probe.py`, `pindiff2.py`, `diff_0d9282d717af/`, `suite_0d92.log`).
