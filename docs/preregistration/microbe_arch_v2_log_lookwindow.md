# SENTINEL-Microbe architecture round v2: the log during the look window (M3)

`docs/preregistration/microbe_arch_v2_log.md` is a GOVERNING file of the freeze candidate (`governing_sha256`), so it
must not change until both looks are scored. Entries from E85 onward go here. This file is not governing. Every time
comes from `date` in the command that writes it.

### E85 — the rehearsal refused on the governing log; the candidate was regenerated (logged 2026-12-14T21:07:36Z)

- **The refusal.** The first rehearsal launch (2026-12-14T21:06:09Z) refused in `TL.verify_governing`: `microbe_arch_v2_log.md:
  changed`. M3 had appended E84 to that log AFTER writing the candidate, and the candidate pins the log as governing
  (`microbe_freeze_candidate_v2.GOVERNING`). The refusal came before any work: no sandbox, no row (rc=1 at
  21:06:39Z). The real look would refuse in the same way, before its claim.
- **The fix.** The candidate was regenerated with no code change, the hashes unchanged and the hold still up:
  - `FREEZE_microbe_candidate.json` sha256 `5edcf3b3b8dc303896aeb445c61e61fb8d82398da1c30b2bf0d3f499ede5d6fa`
    (2026-12-14T21:07Z);
  - the log is pinned at its current sha;
  - `scoring_code_sha256` `0aa7c626…`, `code_pin_row` `52334f124db3`, and `pending` holds the same two lead items.
  It supersedes `b4931528…` (E84).
- **Rule from here.** `microbe_arch_v2_log.md` stays untouched until both looks are scored, as does every other
  governing file of the candidate (31 listed). M3 logs here.

### E86 — rehearsal, first scoring pass: a sandbox gap (not a look fault); harness fixed, scoring half re-run (logged 2026-12-14T23:16:41Z)

- **Prediction half: complete.** It ran from 21:07:36Z to about 22:45Z: 90 prediction files plus the ids and base
  tables, in `round3/look_rehearsal/20261214T210739Z/`.
- **Scenario `base`: FAIL, the GEO family only, and caused by the harness.**
  - `geo_look.tier0_choice` reads `<runs root>/microbe/cv_archv2/lodo/G/tier0_best_choice.json`, which is a PINNED
    artefact of the candidate.
  - The sandbox had redirected the runs root, so the file was missing: FileNotFoundError, then
    `geo_family_not_scored`.
  - In `base`, H-M3 and the events wrote their decision rows, and R-a found no other failure: the only content
    failures listed were the missing GEO r2 and sensitivity rows.
  - In the real look the file is at its real path; the candidate pins it and `verify_artifacts` checks it.
- **Fix, in the harness only** (`scripts/eval/microbe_look_rehearsal.py`; not pinned and in no scoring set, so the
  hold allows it):
  - `sandbox(root, fr)` now copies every pinned artefact of the record that lives under the real runs root into the
    sandbox runs root, after checking each against its pin.
  - The script's sha256 is now `ec4e646e7514…` (accepted version `6bb7dd61…`). Its sha256 is logged in every
    result row, and a copy is kept in the work folder.
- **Run.** M3 stopped the first run during `grab_target_under_10` (23:15:30Z). The scoring half was relaunched at
  23:15:36Z with `--reuse` of the saved prediction half (same candidate `5edcf3b3…`), under the 6 h cap
  (`round3/rehearsal_reuse_6h.sh`).

### E87 — rehearsal re-run 2: `base` passes; the harness's status expectations corrected (logged 2026-12-15T00:06:27Z)

- **Re-run 1** (from 23:15:36Z, with `--reuse`):
  - `base` PASSED: all four decision rows written once (`hm3_targets_passing`, `hm3_label_eligible`,
    `hgeo_targets_passing`, `events_claims`), nothing failed, no content failure, and every status list empty.
  - `grab_target_under_10` FAILED only on the harness's expectation. The look listed both `reserve|log_doc` and
    `timeout|log_doc` as without a sensitivity estimate; the harness expected only reserve.
- **Cause.** On development folds the two routes cover the SAME 1215 rows (shared: 1215). Each is predicted by its own
  route's states. Removing log_doc labels from the "reserve" rows therefore removed them from the timeout rows too,
  and the look was right to list both.
- **Fix, harness only** (`scripts/eval/microbe_look_rehearsal.py`, sha256 now `b92feacace85…`).
  `content_checks` derives the expected status lists from the scenario's edited tables by the scorer's rule (fewer
  than 10 finite labels outside `chem_match == 'time'`). It also requires that:
  - the edited target or route is among them;
  - base derives none;
  - the look's lists match them exactly.
  The r2, sensitivity and event-row checks are unchanged.
- **Run.** M3 stopped re-run 1 at 00:05Z. All six scenarios were relaunched with `--reuse` of the saved prediction
  half.
