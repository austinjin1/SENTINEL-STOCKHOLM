# Review brief — M3E single-look guard (EA transfer look `M3E/test`), revision 3 for the second scoped re-review

**For:** the independent reviewer. **Requested by:** the lead, 2026-11-14, after the second review returned
`fix_then_rereview` (blocking B4: a test escaped its sandbox; four rulings; three overstated guarantees; mutant
N21 surviving; 69 of 87 mutants killed). **Written by:** M3, 2026-11-14. Hashes of the files at this revision are
in `docs/preregistration/microbe_arch_v2_log.md` entry E43; recompute them before you start.

**What this brief claims.** Only what a named test demonstrates. A guarantee is stated at the strength of its test:
"refuses X" means the test shows that refusal and nothing more. Everything else is under "not demonstrated".

## Files (three changed since revision 2)

| File | Role |
|---|---|
| `sentinel/models/microbe/testlook_ea.py` | the guard (482 lines) |
| `tests/test_microbe_ea_testlook.py` | its tests (26 cases; 25 in `tmp_path`, one read-only on the real repository; autouse sandbox sentinel) |
| `docs/preregistration/microbe_arch_v2_deviations_02.md` | §5.3 now names the pre-look metrics the guard exempts (unstamped draft; hash in E43) |

Unchanged: `sentinel/models/microbe/testlook.py` (sha256 `a8def2a4…c5c8`, byte-identical to its HEAD blob; 7/7 tests).

## B4 — the sandbox escape, and what was done

- **What happened.** In the 08:06:59Z run of revision 2's tests, `test_claim_is_tied_to_pid_host_and_freeze` called
  `monkeypatch.undo()`, which reverted the sandbox fixture's `paths.RUNS_ROOT` as well as the pid override; the
  next line's helper then created `<real runs root>/microbe/test_looks/M3E_test/predictions/preds.parquet`
  (4 bytes = `b"pred"`, sha256 `a426dfba…c6ac`) before the guarded call refused. M3 did not notice and E38 did not
  disclose it; the re-review found it; the lead verified the hash and removed the tree (registry row
  `7ff269f78b5a`). The registry held no EA look row before or after (0 rows under any recognised name).
- **Guard fix.** `claim` refuses any non-empty look directory (`_entries` lists every path under it) —
  `test_claim_refuses_a_non_empty_look_directory` (stray prediction, each state file, a note, a nested file, an
  empty `predictions/` folder: each refused with no `TEST_LOOK.json` and no registry row written).
- **Test-suite fixes.** `monkeypatch.undo()` no longer appears; nested overrides use `pytest.MonkeyPatch.context()`.
  An autouse fixture `no_escape_from_the_sandbox` captures the real runs root at import and asserts before **and
  after every test** that `<real runs root>/microbe/test_looks` does not exist. The staging helper refuses to write
  unless `paths.RUNS_ROOT` differs from the real one. Verified after the 08:37Z run: the real path does not exist.

## The four rulings

| Ruling | Fix | Demonstrated by |
|---|---|---|
| `_sha256: None` disabled the freeze tie | `_freeze_sha(freeze)` requires a 64-hex `_sha256`; `claim`, `seal_predictions` and `label_file` all call it first | `test_freeze_dict_without_its_digest_is_refused_everywhere` (None, missing, malformed: refused at claim, seal and label_file; nothing written) |
| `verify_label_pin` public, returned the path in any state | renamed `_verify_label_pin`; callers are `claim` and `label_file` only | `test_no_public_function_returns_the_label_path_outside_the_window` (attribute absent; `label_file` the only public function that returns the label path) |
| `PRE_LOOK_METRICS` in no governing document; a stray row killed the look | names written into deviations file 02 §5.3; `test_rows()` drops rows a later recognised row `supersedes`; `retracted` added to `PRE_LOOK_METRICS` so a lead retraction row unblocks without itself blocking | `test_a_stray_pre_look_row_is_recoverable_by_a_superseding_retraction` (stray blocks; retraction unblocks; a superseding *scoring* row still closes the window) |
| registry failure between `PREDICTIONS_SAVED.json` and the sealed row left a dead look | order is `SHA256SUMS` → row → marker; a retry verifies `SHA256SUMS` against the files present and completes only the missing steps, writing no second row | `test_sealing_is_recoverable_after_a_registry_write_failure` (failure before the row: claim stays open, resume writes one row + marker; failure before the marker: resume writes the marker and no second row; a folder changed since `SHA256SUMS` is not resumed) |

## The three overstated guarantees of revision 2, now each isolated by a test

| Claim | Test |
|---|---|
| the freeze must be the named file in the freeze directory | `test_freeze_must_be_the_named_file_in_the_freeze_directory` (right name wrong directory; right directory wrong name; missing file; default path) |
| every `FREEZE_KEYS` entry is required | `test_every_freeze_key_is_required` (each of the 12 keys removed, and each emptied) |
| the marker's digest must match `SHA256SUMS` | `test_marker_digest_must_match_the_sums_file` (marker edited; `SHA256SUMS` edited) |

## Mutant N21 (O_EXCL on the claim file)

Revision 2's test did not isolate it: the state check refused first. `test_claim_file_write_is_exclusive_independently_of_the_state_check`
bypasses `_state` and `_entries` by monkeypatch, pre-creates another claimant's `TEST_LOOK.json`, and asserts the
claim is refused **and the other claimant's record is byte-identical afterwards** and no `look_claimed` row exists.
This is single-process; see "not demonstrated" for the race.

## What the guard guarantees, at demonstrated strength (test named for each)

1. `load_freeze` refuses: a candidate name; status not FROZEN; empty `authorised_by`; a candidate marker; `looks`
   not an object or with a key outside `LOOKS`; the file outside the freeze directory or under another name; a
   missing file; each `FREEZE_KEYS` entry missing or empty; a missing driver file; `ids_sha256` malformed or not
   matching; the ids file not 0444, not an object, or absent; each design-A fact wrong or missing on either side;
   confirmatory lists absent, empty, not a list, outside the eight heads, or differing between freeze and ids file;
   label block not an object, wrong size, wrong or malformed md5/sha256, relative path, wrong file name, path under
   repo/data/runs root; a code-hash mismatch when `check_code` is true. It normalises `md5`, `sha256` and
   `ids_sha256` to lower case. — `test_candidate_and_unauthorised_freezes_are_refused`,
   `test_freeze_must_be_the_named_file_in_the_freeze_directory`, `test_every_freeze_key_is_required`,
   `test_freeze_needs_the_driver_and_a_frozen_ids_file`, `test_design_a_facts_are_checked_in_freeze_and_ids_file`,
   `test_label_block_pins_and_firewall`.
2. `claim` refuses: a freeze dict without a valid `_sha256`; a freeze with no block for the look; any used or
   scoring row under any recognised name (not a `PRE_LOOK_METRICS` row; not a superseded row); any file under the
   look directory; a failing label pin (wrong sha, changed file, wrong size, missing file) — each with no
   `TEST_LOOK.json` and no registry row written; a pre-existing `TEST_LOOK.json` even with the state and directory
   checks bypassed, without overwriting it. — `test_claim_is_exclusive_and_refuses_used_rows_but_not_setup_rows`,
   `test_a_stray_pre_look_row_is_recoverable_by_a_superseding_retraction`, `test_claim_refuses_a_non_empty_look_directory`,
   `test_claim_file_write_is_exclusive_independently_of_the_state_check`, `test_label_pin_is_verified_before_the_claim`,
   `test_freeze_dict_without_its_digest_is_refused_everywhere`.
3. `require_open_claim` refuses: no claim; sealed; aborted; another pid; another host; another freeze digest. —
   `test_claim_is_tied_to_pid_host_and_freeze`, `test_access_closes_at_sealing_and_sealed_folder_is_verified`,
   `test_abort_closes_the_claim_and_is_exclusive`.
4. `seal_predictions` refuses: a freeze dict without a valid `_sha256`; no open claim of this pid/host/freeze
   (no claim, other freeze, other pid, other host, after abort); an empty folder; a file named like the label
   file; a second seal once the marker exists; a resume whose folder differs from `SHA256SUMS`. It writes
   `SHA256SUMS` nowhere on refusal. — `test_sealing_requires_the_open_claim_of_this_process`,
   `test_claim_is_tied_to_pid_host_and_freeze`, `test_access_closes_at_sealing_and_sealed_folder_is_verified`,
   `test_freeze_dict_without_its_digest_is_refused_everywhere`, `test_sealing_is_recoverable_after_a_registry_write_failure`.
5. `check_sealed` refuses: `SCORED.json` present; no marker; a marker whose digest differs from `SHA256SUMS`;
   `SHA256SUMS` edited; zero, two, or one mismatching `predictions_sealed` row(s); an unlisted file; a modified
   listed file. — `test_access_closes_at_sealing_and_sealed_folder_is_verified`, `test_marker_digest_must_match_the_sums_file`,
   `test_sealed_files_must_match_exactly_one_registry_sealed_row`, `test_scored_marker_alone_closes_the_window_and_is_exclusive`.
6. `label_file` refuses: a freeze dict without a valid `_sha256`; no claim; aborted; another pid, host or freeze;
   not sealed; a bare marker file; anything `check_sealed` refuses; `SCORED.json`; any scoring row under the
   experiments `M3E/test`, `microbe_ea_test` or a split starting `M3E/` or `ea_england` (not a `PRE_LOOK_METRICS` row,
   not an unrelated M3 row); a label file that changed. It returns the path with upper-case pins. —
   `test_label_file_opens_only_in_the_scoring_window`, `test_any_scoring_row_under_any_recognised_name_closes_the_window`,
   `test_scored_marker_alone_closes_the_window_and_is_exclusive`, `test_upper_case_pins_survive_to_the_scoring_window`,
   `test_freeze_dict_without_its_digest_is_refused_everywhere`.
7. `mark_scored` and `abort` raise on a second call; abort writes `look_aborted` and closes the claim; the look is
   then unclaimable. — `test_scored_marker_alone_closes_the_window_and_is_exclusive`, `test_abort_closes_the_claim_and_is_exclusive`.
8. The code hash covers the import closure of the entry points plus the governing texts and changes when a closure
   file changes. — `test_code_hash_covers_the_ea_import_closure_and_governing_texts` (real repo, read-only),
   `test_code_hash_changes_when_a_frozen_file_changes`.

## What is NOT demonstrated (state it as such in your verdict)

- **Everything the driver must do.** `scripts/eval/microbe_ea_final.py` does not exist. Untested: call order,
  `BaseException` → `abort`, `check_code=True` by default, and the **workstream, experiment and metric naming of every
  scoring row** (see the blind spots). The driver needs its own review when written.
- **Blind spots of `test_rows`, by construction:** a row under a `workstream` other than `M3-microbe` (the lead
  wrote two such rows for this workstream on 2026-11-14 — neither a scoring row); a row under an unlisted experiment
  with a split not starting `M3E/` or `ea_england`; a scoring result logged under a `SETUP_METRICS` name. Each is
  invisible to the guard. These are driver and lead obligations, not guard guarantees.
- **Concurrency.** The O_EXCL test is single-process with the state checks bypassed; a two-process race for the
  claim is not exercised. O_EXCL on `TEST_LOOK.json` is the only protection.
- **`verify_data_pins` and `verify_artifacts`** are the NEON functions re-exported; tested in `tests/test_microbe_testlook.py`.
- **The I-08 count-only script** and the **registry writer** (`sentinel.core.registry.log_result`) are not part of this
  guard; `_log` is exercised only through the sandboxed registry file.
- **The sandbox sentinel** detects an escape into `<real runs root>/microbe/test_looks` only; a test that wrote
  elsewhere under a real root would not be caught by it (none does by construction: the staging helper asserts the
  runs root is patched, and the fixture patches all five roots).

## Questions for this re-review

1. Reproduce B4 against the fixed module: with any file under the look directory, can `claim` succeed?
2. Can `seal_predictions` or `label_file` be reached with a freeze dict whose `_sha256` is missing, None or malformed?
3. Does the resume path of `seal_predictions` admit a folder whose contents differ from `SHA256SUMS`, or write a
   second `predictions_sealed` row in any ordering of failures?
4. Does the `supersedes` handling in `test_rows` let a scoring row be hidden by a later row? (Intended: a superseding
   row is judged by its own metric; `test_a_stray_pre_look_row…` covers a scoring row superseding a scoring row.)
5. Re-run the mutant set; report survivors and whether each is a real gap or equivalent. N21 should now be killed.
6. Confirm `testlook.py` is byte-identical to the E43 hash and that `<real runs root>/microbe/test_looks` does not
   exist after your run.

## How to run (campaign rule: at most 4 threads, one suite at a time)

    cd /home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
      /home/bcheng/miniconda3/envs/sentinel2/bin/python -B -m pytest -q -p no:cacheprovider tests/test_microbe_ea_testlook.py
    OMP_NUM_THREADS=4 /home/bcheng/miniconda3/envs/sentinel2/bin/python -B -m pytest -q -p no:cacheprovider tests/test_microbe_testlook.py
    ls /home/bcheng/STOCKHOLM/sentinel_runs/microbe/test_looks   # must not exist

Do not install anything into `sentinel2`. Do not create `FREEZE_microbe_ea.json`, `microbe_ea_ids.json` or any label
file outside `tmp_path`. No acquisition is authorised by this review.

## Verdict format
`pass` / `pass with changes` / `fail`, with the sha256 of the three files reviewed, the test output (counts, rc), the
mutant table, the result of the `ls` above, and your name or agent id. Send to the lead; M3 logs it.
