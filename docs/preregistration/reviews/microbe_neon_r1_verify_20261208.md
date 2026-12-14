# M3 SENTINEL-Microbe, NEON: R-1 verify of code pin `2c07deed365e` (follow-up to the I-05 re-review)

- **Reviewer:** independent and read-only.
  - Nothing was edited except this file.
  - No registry row was written and nothing was fitted.
  - No NEON test-block or England label was read.
- **Pin under review:** `2c07deed365e` (`microbe_round3/code_pin`), registered 2026-12-09T01:50:34Z, 45 files.
- **Compared with:** `8f8499946f6a`, through my copy of it.
  - The copy's 45 files were hash-checked equal to that pin at 00:37:21Z.
  - That pin is not to be used for the look (lead erratum, file time 00:51:27Z).
- **Times:** every time below comes from `date -u` output or from `stat`. This file's write time is its file-system modification time.

## Verdict: PASS

The R-1 code in `2c07deed365e` passes code items 1–7.

**The look rehearsal (item 8) has not run.** It cannot run yet: it needs a candidate that carries the event maps and the closed pre-fit.
- Its script covers the cases I would require once two additions are made: R-a and R-b below.
- Logging the script's sha256 is enough, provided R-b is added. Pinning the script is not needed.
- A passing run on the final candidate is still required before the freeze. I will verify its rows when it has run.

| # | Item | Result |
|---|---|---|
| 1 | No non-finite row is ever logged; a record without a value becomes a status on `hm3_targets_passing`, `hgeo_targets_passing` or the new `events_claims` | PASS |
| 2 | Each family (H-M3, H-GEO, events) is computed and checked (finite value, `log_result` arguments, serialisable) before its first row is written | PASS. A residual I/O window remains (N-2). |
| 3 | The sensitivity can never stop a family: its failure is recorded and the family completes | PASS |
| 4 | Probe D: an event with n = 0 becomes a status | PASS |
| 5 | Write-once records are serialised before the file is created; `mark_scored` always marks the look | PASS |
| 6 | Tests: my probes A–D; the 19 new tests fail on `8f8499946f6a`; the suites pass | PASS: 109 passed on `2c07deed365e` (M3 reported 87 on a smaller file set) |
| 7 | Fit modules, event-run code and the maps writer are unchanged | PASS |
| 8 | Look-rehearsal script: scenario coverage, and whether it must be pinned | Coverage adequate once R-a and R-b are added. Logging the sha256 is enough, with R-b. Not run yet. |

## Pin, supersession, tree

**Supersession.** `extra.supersedes` reads: `8f8499946f6a; bc91f7f24588 (FAILED: the GEO scorer crash; never for the look); 1aee8a9083b4 (unreviewed stopgap); 17109135a345; 24dd544db367; 29a1496307bc; fdc37cc47896`.
- Both required ids are named, and `bc91f7f24588` is marked as never for the look.
- The top-level `supersedes` is null, as on every earlier NEON pin. No guard reads code-pin supersession.
- `2c07deed365e` is the only NEON pin after `8f8499946f6a` (20 NEON pin rows at 02:08:06Z, 02:29:00Z and 03:24:57Z).

**Against `8f8499946f6a`.** No file was added or removed. The seven changed files are the ones M3 named:

| File | Lines added | Lines removed |
|---|---|---|
| `scripts/eval/microbe_final.py` | 76 | 47 |
| `sentinel/models/microbe/geo_look.py` | 49 | 30 |
| `sentinel/models/microbe/testlook.py` | 97 | 2 |
| `scripts/eval/microbe_code_pin.py` (strings only) | 14 | 7 |
| `tests/test_microbe_ssb_scoring.py` | 154 | 0 |
| `tests/test_microbe_i05.py` | 75 | 2 |
| `tests/test_microbe_event_maps.py` | 88 | 0 |

`data_content_sha256` is unchanged.

**Tree.** All 45 files equal the pin at 01:50:40Z, 02:29:00Z and 03:24:57Z. Every test below ran on my copy of the pin. That copy was taken at 01:50:52Z and all 45 files were hash-checked equal to the pin.

**Item 7.**
- **Fit modules.** `FIT_MODULES + EXTRA_FIT_MODULES` (11 files) are byte-identical in `17109135a345`, `bc91f7f24588`, `1aee8a9083b4`, `8f8499946f6a`, `2c07deed365e` and the tree.
- **Event-run code and maps writer.** These four files have the same hash in both pins and in the tree:
  - `scripts/eval/events_microbe.py`
  - `sentinel/events/microbe.py`
  - `sentinel/eval/events.py`
  - `scripts/eval/microbe_event_maps.py` (the maps writer)
- **Also unchanged:** `seed_rule.py`, `evaluate.py`, `prefit_look.py` and the candidate writer.
- **`sentinel/core/registry.py`.** `check_rows` copies this file's refusals. It is not in the code pin, but it is in the scoring-code closure (43 files, `testlook.import_closure`), so the FREEZE's code hash covers it. It is byte-equal to my 00:37Z copy.

## Items 1–5: reading the diff against `8f8499946f6a`

**Item 1: no non-finite row.** Every value now passes `TL.finite` before a row is built. A value that fails gets no row and is recorded on its family's decision row:

| Family | Not logged as a row | Recorded on |
|---|---|---|
| H-M3 (`microbe_final.score`) | a (route, target) whose R² is not finite (`targets_not_logged`); a sensitivity record without an estimate (`sensitivity_not_estimable`, via `TL.sensitivity_rows`); a sensitivity failure (`sensitivity_failed`) | `hm3_targets_passing` |
| H-GEO (`geo_look.score`) | the same three keys | `hgeo_targets_passing` |
| Events (`score_events`) | a Brier or ΔBrier that is not finite (`rows_not_logged`) | `events_claims`, which also carries every claim, status and power flag and is always written |

- `check_rows` refuses NaN, ±inf and None. That is stricter than `log_result`, which refuses NaN and None but would log ±inf.
- The only other rows on the look path are `TL._log` rows, whose value is 1.0 or a file count.

**Item 2: every family is checked before its first row.** `TL.log_family(rows)` runs `check_rows` over all rows before the first `log_result`. For each row, `check_rows`:
- binds it to `log_result`'s signature;
- requires a finite value;
- converts `ci_low`, `ci_high` and `n` the way `log_result` does;
- serialises it the way `log_result` writes it (`json.dumps(..., default=str)`).

H-M3, H-GEO and events each build all their rows and then call `log_family` once. If a check fails:
- **H-GEO:** no GEO row is written; the driver records `geo_family_not_scored`.
- **Events:** no event row is written; `event_track_not_run` records "FAILED after the seal".
- **H-M3:** no row is written and `score` raises (N-3).

**Item 3: the sensitivity cannot stop a family.**
- `TL.descriptive_sensitivity(compute, rows_of)` runs both the computation and the row building, including that step's own `check_rows`, inside one `try`.
- Any exception leaves the sensitivity with no rows. The tail of the traceback goes to `sensitivity_failed` on the decision row.
- H-M3 calls it once per route; H-GEO calls it once.
- The Y-I1 fix holds: GEO builds `refs_by_target` inside `_sens`, so the B4 step's re-bound `refs` is not used.

**Item 4: probe D.**
- `EV.state_metrics` returns NaN for an event with no scorable row; it does not raise.
- The new code puts `E5b_brier` and E5b's ΔBrier rows in `rows_not_logged`. It logs E4a in full and writes `events_claims`, with no claim for E5b.
- Small and degenerate inputs did not make `state_metrics` or `compare_routes` raise (03:24:19Z–03:24:46Z): n = 0, n = 1, one group, all positive, no positive, and p exactly 0 or 1.

**Item 5: write-once files and `mark_scored`.**
- `_excl_write` serialises the record before `os.open(O_CREAT | O_EXCL)`. A record that cannot be serialised therefore leaves no half-written file. The claim, abort, seal and scored records all use this writer.
- `mark_scored` tries the serialisation first. On `TypeError` or `ValueError` it writes the time, the error and the summary keys instead. It is still write-once.

## Item 6: tests

| Run | Code | Tests | Result | Time (UTC) |
|---|---|---|---|---|
| My probes A–C (`r1probe/test_r1_probe.py`) | `8f8499946f6a` | 3 | **3 failed** (see below) | 00:42:59–00:50:19 |
| My probe D (`r1probe/test_r1_probe_events.py`) | `8f8499946f6a` | 1 | **failed** (see below) | 01:13:05–01:14:40 |
| My probes A–D | `2c07deed365e` | 4 | **4 passed** (see below) | 01:55:20–02:07:03 |
| M3's 19 new tests, except the three that adopt my probes A–C | `8f8499946f6a` code with the new tests | 16 | **16 failed** | 02:07:18–02:23:12 |
| The 12 fast ones again, to record why they fail | same | 12 | **12 failed** (see below) | 02:23:36–02:27:02 |
| The nine NEON files: `test_microbe_i05`, `_geo_look`, `_testlook`, `_event_maps`, `_dev06_neon`, `_prefit_look`, `_prefit_extra`, `test_events`, `test_microbe_ssb_scoring` (full) | `2c07deed365e` | 109 | **109 passed**, exit 0 | 02:27:39–03:23:54 |

**Why my probes fail on `8f8499946f6a`:**
- **A and B:** a ValueError escapes `score` after 16 and 15 `r2` rows. No decision row is written, and GEO, the event track and `mark_scored` never run.
- **C:** 13 GEO rows are written, then `geo_family_not_scored`, with no `hgeo_targets_passing`.
- **D:** E4a's 5 rows are written, then a ValueError at `E5b_brier`.

**What my probes show on `2c07deed365e`:**
- Every decision row is written and nothing raises.
- A, B and C list the short records under `sensitivity_not_estimable`.
- D writes E4a and `events_claims` and no row for E5b.

**Why the 12 fast tests fail on `8f8499946f6a`:**
- Eight fail because the new helpers do not exist yet: `log_family` (6 cases), `sensitivity_rows` and `descriptive_sensitivity`.
- Four fail on substance:
  - a write-once file is left half-written;
  - `mark_scored` raises `TypeError` on a tuple key;
  - `log_result` refuses NaN at `E5b_delta_brier_vs_train_prevalence`;
  - `log_result` refuses NaN at `E5b_brier`.

**The other new tests on `8f8499946f6a`:**
- The four end-to-end R-1 tests also fail on substance. The kept log shows the NaN refusal in the H-M3 short-record test and the missing `hgeo_targets_passing` in the GEO short-record test.
- I did not re-run M3's copies of probes A–C on the old code. They make the same edits as my probes, which failed on the same code.

M3's 87 covers fewer files: M3 did not run `test_microbe_geo_look.py` or `test_events.py`.

## Item 8: the look rehearsal (`scripts/eval/microbe_look_rehearsal.py`)

**State.**
- sha256 `1e95ef4b9463d4464d185c155598d8b3960491ca4eb94089bf1b48a446ef29cd`, 289 lines.
- Written at 01:51:01Z, after the pin. It is not in the pin, and it was unchanged at 03:24:57Z.
- **Not run yet.** At 03:24:57Z there was no `microbe_round3/look_rehearsal` row and no work folder.
- **It cannot run yet:**
  - The current candidate (21:45:55Z) has no `event_maps` key, so `check_event_maps`, which the script calls first, would refuse it.
  - The candidate's pre-fit is still pending.

**What it does.**
- **Prediction half, run once, on development rows only.** `load_design` defaults to `allow_holdout=False`, and the GEO labels come from the development G design.
- **Each scenario** gets a fresh sandbox: runs root, registry, processed tables, GEO label file and `FREEZE_DIR`. In it the script claims, seals, runs `microbe_final.score` (H-M3 on both routes, H-GEO, the events, the sensitivities and the decision rows), then runs `mark_scored`.
- **A scenario passes when** all of these hold:
  - each of the four decision rows is written exactly once;
  - no value is non-finite;
  - there is no `geo_family_not_scored` and no `event_track_not_run`;
  - `score` and `mark_scored` complete;
  - `SCORED.json` is written.

**The sandbox cannot reach the real look.**
- Every write in claim, seal, scoring and `mark_scored` resolves its path when it is called. The five paths are `paths.RUNS_ROOT`, `REGISTRY_PATH`, `PROCESSED`, `G.dataset_dir` and `TL.FREEZE_DIR`; all five are redirected before the claim and restored in `finally`.
- The real registry receives only `microbe_round3/look_rehearsal` rows with split `rehearsal/<scenario>`. `testlook.is_test_row` does not count these, so they can neither block nor spend `M3/test`.
- `TrainingRun` writes only the training log.

**Scenario coverage.** Four scenarios repeat the faults found:

| Scenario | Repeats |
|---|---|
| `route_time_matched` | probe A |
| `grab_target_under_10` | probe B |
| `geo_short_sensitivity` | probe C |
| `event_without_rows` | probe D |

`base` and `sparse_confirmatory_target` are additions I agree with: in the second, 12 labels go through the main loop, the baseline comparison and B4. These six are the edge cases I would require. The gap is in the pass rule.

**Required additions before the rehearsal counts:**
- **R-a: check content, not only structure.** As written, the pass rule would accept a scorer that dropped every R² as "not finite", or whose sensitivity always failed: the decision rows would still be written and no value would be non-finite. Add two checks:
  - **In `base`:** these must all be empty: `targets_not_logged`, `sensitivity_not_estimable` and `sensitivity_failed` (for H-M3 and H-GEO), and `rows_not_logged` (for events). Development rows are parent-matched except at most one per target (amendment A.1). There must also be one `r2` row per (route, target) with at least 10 labels.
  - **In each edge scenario:** the status lists must hold exactly the edited target(s), as M3's unit tests already require.
- **R-b: record the scoring code that ran.** The rows log the script's and the candidate's sha256, but not the code that was exercised:
  - `load_record` keeps the candidate's stored `scoring_code_sha256` and recomputes it only when it is absent.
  - The rows' `code.package_hash` covers `sentinel/` but not `scripts/eval/microbe_final.py`.

  So the script should:
  - log `TL.scoring_code_sha256()` computed at run time;
  - refuse a run whose value differs from the candidate's, and under `--reuse` from the earlier run's;
  - keep a copy of itself in the work folder, so the logged sha256 can be checked later.

**Optional additions:**
- an event with scorable rows but no positive one (n_pos = 0);
- a GEO prediction failure (the `NOT_RUN` marker), so that `geo_family_not_scored`, the event track and `mark_scored` are seen together.

**Pinning: not needed.** The rehearsal is evidence about the frozen code; it is not part of the look. With R-b, each result row ties the run to the FREEZE's code hash, which the look itself checks, and to the script's sha256. With a copy of the script kept, that sha256 can be checked later. If R-b is not added, the script should be pinned instead.

**Not covered, by design.**
- `predict_and_seal` itself is not exercised, because the holdout can only be read under a claim. The rehearsal runs the same writers on development folds.
- The look passes the plain holdout design to `geo_look.predict`, while the rehearsal passes `archv2.attach_master(...)`. This does not matter: predicting from pinned states (`prefit.predict_state`) builds features only and never reads the attached GEO columns.

## Notes (non-blocking)

- **N-1 (disclosure).** The NaN refusal was already in `8f8499946f6a`, which my I-05 re-review passed. I found it after that pin was stamped, while waiting for this pin.
- **N-2 (Low; what item 2 leaves open).** `log_family` still writes one row at a time, and each `log_result` call recomputes `code_state()`. That call runs `git` three times and computes `package_hash`, which reads all 504 `.py` files under `sentinel/` (6.2 MB); one call took 0.05–0.08 s at 03:24:50Z.
  - Other workstreams edit files there; I saw edits at 01:12:59Z and 01:13:59Z.
  - A file deleted or renamed away under `sentinel/` during that window would raise FileNotFoundError part-way through a family.
  - An edit in that window changes `package_hash` between rows of the same family.
  - Fix: build the entries once per family and append them in one write, or hold edits to `sentinel/` while the look scores.
- **N-3 (Info).** If an H-M3 row ever failed `check_rows`, `score` would raise with nothing logged. The look would stay sealed with no scoring row, and a rescore under the same code would fail the same way. That is the all-or-nothing rule as asked. The rehearsal is what must show that no H-M3 row can fail the check.
- **N-4 (Low; outside R-1).** The FREEZE's code hash is checked once, in `load_freeze`, before the claim. The driver imports most of the scoring path inside functions (`sentinel.eval.events`, `sentinel.events.microbe`, `evaluate`, `prefit_extra`, `bootstrap` among them), so each of those modules is read from disk when first used.
  - An edit during the look to one of the 43 closure files would run code that the freeze did not hash. Several of these files are shared with other workstreams (`sentinel/core`, `sentinel/eval`).
  - Fix: import the closure at the start, or re-check `scoring_code_sha256()` before the first scoring row and record it on the decision rows. Hold edits to those files while the look runs.
- **N-5 (Info).** Item 3 covers the sensitivities. The event track computes every event, inferential or descriptive, in one loop, so an exception in any event still stops the event family. It would stop atomically and be recorded as failed. I found no input that makes the event metrics raise; see item 4.
- **N-6 (Info).** The look's own state files record local time with no UTC offset: `testlook` writes `claimed`, `aborted`, `saved` and `scored` with `time.strftime`, and the host's zone is America/New_York. Registry rows are in UTC.
- **N-7 (Info).** Some times in `microbe_arch_v2_log.md` are not the time of writing:
  - E69 says "logged 2026-12-09T02:17Z" and "State at 02:17Z", but the file was last written at 02:16:24Z.
  - The earlier heading "Closing (2026-12-09T00:45Z)" was already in the file when it was written at 00:35:42Z.

## Scratch

Everything is under `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/`:
- **Probes and their logs:** `r1probe/test_r1_probe.py`, `r1probe/test_r1_probe_events.py`, `r1probe/base_8f84.log`, `r1probe/new_2c07.log`, `r1probe/failbefore_8f84.log`, `r1probe/failbefore_units_8f84.log` and `r1probe/suite_2c07.log`.
- **Copies of the code:** `r1base/` (`8f8499946f6a`), `r1new/` (`2c07deed365e`) and `r1fb/` (`8f8499946f6a` with the new tests).
- **Diffs:** `r1v/diff_2c07deed365e/`.
