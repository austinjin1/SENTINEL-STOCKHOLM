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

### E88 — the FULL look rehearsal PASSES, 6 of 6; the freeze inputs (logged 2026-12-15T02:53:18Z)

**From command output.** `round3/rehearsal.status`: begun 2026-12-15T00:06:12Z; **end rc=0 at 2026-12-15T02:52:44Z**,
72 GB free, inside the 6 h cap. Work folder `round3/look_rehearsal/20261215T000615Z`, reusing the prediction half of
`20261214T210739Z`.

| scenario | edit | pass | decision rows | rows (`scenario_pass` / `decision_rows_written`) |
|---|---|---|---|---|
| base | none | yes | 4 of 4 | `623f8b289c72` / `242170658b8a` |
| grab_target_under_10 | reserve log_doc keeps 5 of 1147 labels | yes | 4 of 4 | `d280a0d536da` / `ce076459f155` |
| sparse_confirmatory_target | reserve log_tp keeps 12 of 1183, 4 outside time-matching | yes | 4 of 4 | `4782ae8fcba6` / `54f45b65d84f` |
| route_time_matched | 1210 of 1215 reserve rows time-matched | yes | 4 of 4 | `a00c2896489c` / `795fad51a7e5` |
| geo_short_sensitivity | GEO ph keeps 12 labels, 4 outside time-matching | yes | 4 of 4 | `07d52674f07d` / `3dffdf81fcb7` |
| event_without_rows | event E1_do5: timeout do loses every label | yes | 4 of 4 | `587f0aaeecd0` / `bdbcc5d98bdc` |

In every scenario:
- no family failed and nothing non-finite was logged;
- `mark_scored` ran;
- R-a held: the r2, sensitivity and event rows were all as expected, and every status list was exact;
- R-b held: the code at start and end was `0aa7c626…` (= the candidate's).

The script's sha256 is `b92feacace85…`.

**Freeze inputs (read at 2026-12-15T02:53:18Z).**
- Candidate `docs/preregistration/FREEZE_microbe_candidate.json`, sha256
  `5edcf3b3b8dc303896aeb445c61e61fb8d82398da1c30b2bf0d3f499ede5d6fa`. It is unchanged since the rehearsal.
- `scoring_code_sha256` (NEON) `0aa7c626ad4cd62ed5e250432fcd93e4e806b5535376f22b469fba4629d82dd3`. England's is
  `201aa7d187435c7531abfca525abca9060f20c37bb5476e3abf1fc1523095344`.
- Code pin `52334f124db3` (45 files) and England pin `028af755c1c1` (61 files) both match the tree. Their stamp
  row is `83e32ddba4e0`.
- Closed pre-fit `PREFIT_CLOSED.json` `52e6361c…` (row `ea661a5b8b81`).
- Event maps `2a03cdde…` (row `62a6187faf5b`).
- M\* `ens_ridge_v4clr+xgb_v4clr`; M\*_GEO `xgb_v4mr`.
- `pending` holds only lead items: the GEO-extension review (ruling I-05), and the git commit and public push.
- EDIT_HOLD_ACTIVE has been up since 2026-12-14T21:05:40Z. No `FREEZE_microbe.json` exists.

### E89 — the FREEZE step prepared for the lead (logged 2026-12-15T02:55:29Z)

**Writer** `scripts/eval/microbe_write_freeze.py` (new; sha256 `9165d0d4e1359df4f033cb51425938ffa6ee8ce9c71464d3a65e30c3ae9be1a1`).
- It is not pinned and is in neither scoring set (`pin_impact.py`), so the edit hold allows it.
- Dry run by default; `--write` writes `FREEZE_microbe.json` once (O_EXCL, 0444).
- **It adds:** `status` FROZEN, `authorised_by`, `authorised` (date), `frozen_utc`, `candidate_sha256`,
  `pending_at_candidate` and `pending_resolved`.
- **It removes:** `NOT_A_FREEZE` (and any other candidate marker) and `pending`. Every other key is copied unchanged.
- **It refuses** on:
  - a wrong candidate sha256;
  - a NEON hash that is not the expected one or the candidate's;
  - a wrong England hash;
  - an existing FREEZE;
  - any registry row of M3/test or M3/test_b, or an existing look folder;
  - the hold marker being down;
  - pending items without `--pending-resolved`;
  - a guard check failing: required keys, split pin, data pins, artefacts, governing files.
- **After `--write`** it runs `load_freeze` (with the code hash), `verify_data_pins`, `verify_artifacts`,
  `verify_governing` and `check_event_maps`. The look itself then runs `check_before_claim` (CPU, ≤ 6 h) and the
  N-4 preload and re-check.

**Exercised** (from command output):
- Refusals seen: no `--pending-resolved`, wrong candidate sha, wrong NEON hash. The existing-FREEZE and existing
  look-row refusals passed in a tmp sandbox (scratch `fw/`, 2 passed).
- A dry run with authorised_by "DRY RUN (M3)": every check ok (hashes `0aa7c626…`/`201aa7d1…`, candidate
  `5edcf3b3…`, 31 governing files). Nothing was written; `FREEZE_microbe.json` does not exist.

**Pre-freeze commit.** HEAD `2841be3` already holds the candidate `5edcf3b3…`, the maps file, `testlook.py`, the
rehearsal script `b92feacace85…` and the governing log, all clean in `git status`. Still uncommitted on the M3
side:
- `docs/preregistration/microbe_arch_v2_log_lookwindow.md` (E86–E89);
- `scripts/eval/microbe_write_freeze.py`.
Neither is in a scoring set or in the candidate's governing list.
