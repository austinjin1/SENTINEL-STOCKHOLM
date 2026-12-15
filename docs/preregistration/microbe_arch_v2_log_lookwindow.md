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

### E90 — pre-freeze review: F-1 fixed in code (lead option a), G-1, G-2, W-1 to W-3, R-1, E87-a; NEON pin `a8b9de129914` (logged 2026-12-15T04:26:00Z)

**Review** `reviews/microbe_neon_freeze_review_20261215.md`: PASS WITH FIXES, with one blocking item, F-1.
- **Lead ruling:** option (a), the code computes the stamped rule.
- **G-1:** m is fixed at 16 (H-M3) and 8 (H-GEO).
- **Route:** lower the hold for these files only, fix with tests, re-pin, the reviewer's targeted re-check, re-stamp,
  rebuild the candidate, re-run the rehearsal's scoring half (6 of 6), then raise the hold again.

**Hold lowered** at 2026-12-15T03:25:11Z for these four files only, via `RELEASED` lines in `EDIT_HOLD_ACTIVE`;
`pin_impact.py` honours them: `scripts/eval/microbe_final.py`, `sentinel/models/microbe/geo_look.py`,
`sentinel/models/microbe/seed_rule.py` and `scripts/eval/microbe_code_pin.py`. Every other scoring file stays held.

**Fix.**
- **H-M3 (`microbe_final`).**
  - `hm3_roles` assigns one model per reference role per target, or refuses. The roles are tier0 (from the pinned
    `cv/lodo/tier0_best_choice.json`), rf_genus, xgb_genus, fusion and context_genus.
  - Holm runs per role and unit over the 16 stamped (route, target) hypotheses, through `holm_fixed`. A hypothesis
    without a finite p enters with p = 1, so it is not rejected and m stays 16.
  - A target passes only if every role's comparison is Holm-significant on both units with a positive difference
    (intersection–union).
  - `hm3_targets_passing` records `holm` = {grouping, m, roles, filled_as_not_rejected, hypotheses_not_scored}.
- **B4.** It is keyed by role, and `seed_rule.b4_check(..., family_keys=...)` holds the family fixed (16 for H-M3,
  8 for H-GEO), missing entries at p = 1.
- **H-GEO (`geo_look`, G-1).** Both the seed-mean Holm and B4 have m fixed at 8. `hgeo_targets_passing` records
  `holm` = {m, filled_as_not_rejected, targets_not_scored}, so all 8 targets are reported.
- **Unchanged:** the strongest-simple-baseline Holm (`prefit_extra.ssb_compare`). It is its own deviations-02
  family, and `prefit_extra.py` may not be edited.

**Tests.**
- `tests/test_microbe_f1_holm.py` (new, 4 tests):
  - one model per role;
  - the review's xgb case, where p = 0.01 was rejected in the name family of 4 and is not rejected in the role
    family of 16;
  - m stays 16 with missing or NaN entries;
  - B4 with a fixed family.
- An end-to-end test in `tests/test_microbe_ssb_scoring.py`: reserve log_doc has 5 labels; the H-M3 holm m is 16,
  with that hypothesis not scored and filled; GEO m is 8.
- The fixture writes the tier-0 choice file. Three B4 stand-ins in that file now pass `**kw` through.
- `tests/test_microbe_design_targets.py` (new, E87-a): `add_targets` against the protocol §3 floors, written out
  independently.
- **On the new code:** the full NEON suite plus the England look tests gave 148 passed and 3 failed; the 3 were the
  stand-ins above, fixed and then 7 of 7 passed. The new `add_targets` test passes.
- **On `52334f124db3`:** all 5 F-1/G-1 tests FAIL (`hm3_roles` and `holm_fixed` missing, `family_keys`
  unknown, no `holm` record). The 3 `add_targets` tests pass there too, as expected: they cover existing
  behaviour.

**Install.**
- No lane was running, so no pause was needed. The seven files were installed at 04:25:35Z, byte-equal to the tested
  copy.
- NEON pin **`a8b9de129914`** was registered at 04:25:35Z: 47 files, all matching. It supersedes `52334f124db3`.
- **New scoring hashes:**
  - NEON `20343b04c74f4d5505e43f753cdba3a73f499aa9cbe3825393de6e11d0e7b7f0`;
  - England `6f2c66da393fbad8e8ce8999fa431dbe3dc916ab988a7efeb7b79500a7a5f68b`. It moved because `geo_look.py` and
    `seed_rule.py` are in the England set via the `sentinel/models/microbe/*.py` glob.
  - The England code pin `028af755c1c1` (61 files) still matches; it lists none of the changed files.

**Other items.**
- **G-2:** at 03:27:59Z both tier-0 choice files and `microbe_geo_power.json` were made 0444, with their sha256
  values unchanged (`3417e66a…`, `2960fdde…`, `b5d321c1…`).
- **W-1/W-2/W-3:** the FREEZE writer reads the candidate's bytes once and hashes, checks and builds from those bytes,
  and re-hashes the written file against `load_freeze`. Its docstring now covers `pending_at_candidate` and what to
  do if a post-write check fails. The writer's sha256 is now `c073663c0b04…`.
- **E87-a (harness):** the rehearsal oracle counts finite RAW values (`TARGETS[t][0]`), sharing no transform with the
  scorer. The script's sha256 is now `785fa942ef78…`.
- **R-1 (note):** in `rehearsal_results.json` of `20261215T000615Z` and in rows `623f8b289c72`, `d280a0d536da`,
  `4782ae8fcba6`, `a00c2896489c`, `07d52674f07d` and `587f0aaeecd0`, `expected_status` holds the hand-written,
  pre-derivation sets. The sets that governed E88's checks were the derived ones (E87).

**Next.**
1. The reviewer's targeted re-check of `a8b9de129914`, then the lead's re-stamp.
2. Rebuild the candidate (new `scoring_code_sha256`).
3. Re-run the rehearsal's scoring half on the saved predictions, 6 scenarios.
4. Remove the `RELEASED` lines, so the full hold is up again.

### E91 — F-1 re-check PASS; the pin record exported for the lead's stamp (logged 2026-12-15T04:39:22Z)

- **Lead.**
  - The re-check (`reviews/microbe_neon_f1_recheck_20261215.md`) is PASS, and F-1 and G-1 are closed.
  - The ruling `microbe_round3_lead_ruling_f1_holm_20261215.md` is not yet stamped.
  - Ruling item 3: the strongest-simple-baseline family has m fixed at 14 (H-M3) and 8 (H-GEO), with missing entries
    counted as not rejected. If any entry is missing or NaN, `label_eligible` is recomputed from the logged
    `vs_strongest_simple_baseline` p-values and the record discloses it. `prefit_extra.py` is not edited.
- **Pin record exported** (`scripts/eval/microbe_pin_record.py --row a8b9de129914`, with the two reviews):
  `docs/preregistration/microbe_code_pins/code_pin_a8b9de129914.json`, 0444, sha256
  **`cbc9e862e5638ca358aa4f97915cf2dd4afce1245df061fe393cbd6a5869968c`**.
  - It holds the registry row `a8b9de129914` (2026-12-15T04:25:35Z, 47 files).
  - Reviews: `microbe_neon_freeze_review_20261215.md` `32696968…` and `microbe_neon_f1_recheck_20261215.md`
    `0bbc0c62…`.
- **Next (ruling item 4):** after the stamp, rebuild the candidate, then re-run the rehearsal's scoring half (6
  scenarios), then verify item 5, then raise the full hold, then the FREEZE.

### E92 — re-stamp 190e5cf3ed91; candidate rebuilt; the scoring half relaunched on the saved predictions (logged 2026-12-15T04:45:48Z)

- **Lead.** The re-stamp is row `190e5cf3ed91` (metric `round3_pins_a8b9de129914_028af755c1c1_stamp`), and it
  supersedes `83e32ddba4e0`. The stamped scoring hashes are NEON `20343b04…` and England `6f2c66da…`.
- **Old stamp metric.** No guard looks for it. A grep of `sentinel/` and `scripts/` for `83e32ddba4e0` and
  `round3_pins_52334f124db3` finds nothing. `52334f124db3` appears only in the `supersedes` text of
  `microbe_code_pin.py`.
- **Hashes before the rebuild.** `TL.scoring_code_sha256()` is `20343b04c74f4d5505e43f753cdba3a73f499aa9cbe3825393de6e11d0e7b7f0`
  and `EA.scoring_code_sha256()` is `6f2c66da393fbad8e8ce8999fa431dbe3dc916ab988a7efeb7b79500a7a5f68b`. Both are as
  stamped.
- **Candidate rebuilt** (`microbe_freeze_candidate_v2.py`, rc=0). `FREEZE_microbe_candidate.json` has sha256
  **`9c8482e4048e762c4178232751dade910142244c5d757a1ea9b606fe69f467ed`**. Its fields:
  - `scoring_code_sha256` is `20343b04…`;
  - `prefit.code_pin_row` is `a8b9de129914`;
  - `pending` has 2 lead items;
  - `governing` has 31 files.
- **Changes from the old candidate `5edcf3b3…`.** Only `created`, `scoring_code_sha256`,
  `prefit.code_pin_row` and two `artifacts` entries changed (`seed_rule.py` and `microbe_code_pin.py`).
  `model`, `model_geo`, `data_snapshots`, `split_sha256` and the rest of `prefit` are identical.
- **Rehearsal harness** (`microbe_look_rehearsal.py`, unpinned, in no scoring set; `pin_impact` rc=0).
  - It gains `--reuse-candidate`. With `--reuse` on a rebuilt candidate, it requires two things:
    1. the copy's sha must be the earlier run's `candidate_sha256`;
    2. `model`, `model_geo`, `data_snapshots`, `split_sha256` and `prefit` (`code_pin_row` aside) must be
       equal.
  - It records `reuse_candidate` in the config.
  - The new script sha256 is `14c19dac6de602ba0a487c8c76153d20743aa000f162eeca8abd1c7a7b1842db`.
  - The old candidate copy is kept 0444 at `sentinel_runs/microbe/round3/candidate_5edcf3b3_predicted_from.json`.
- **Relaunched.** `round3/rehearsal_reuse2_6h.sh` (6 h cap, 65 GB watchdog) runs `--reuse 20261214T210739Z`.
  The work folder is `look_rehearsal/20261215T044112Z`.

### E93 — scoring half 6/6 on candidate 9c8482e4048e; item-5 checks pass; full hold raised; writer dry run clean (logged 2026-12-15T06:49:56Z)

- **Rehearsal** (`look_rehearsal/20261215T044112Z`).
  - The status file has it begun 2026-12-15T04:41:09Z and ended at 06:48:41Z with rc=0.
  - The config records:
    - `candidate_sha256` `9c8482e4…`;
    - code at the start `20343b04…`;
    - script `14c19dac…`;
    - `reuse_candidate` `5edcf3b3…`, with all five prediction inputs equal.
  - Scenario pass rows in the real registry, each with `decision_rows_written` = 4:

    | Scenario | Pass row |
    |---|---|
    | base | `b4c50805d950` |
    | grab_target_under_10 | `4ec9def2772a` |
    | sparse_confirmatory_target | `8780cec190f1` |
    | route_time_matched | `b375c37009c1` |
    | geo_short_sensitivity | `e3ac0147595c` |
    | event_without_rows | `1a44865bc7dd` |
- **Item 5** (a read-only check over each sandbox registry; all six OK).
  - `hm3_targets_passing`: `holm.m` = 16, and `holm.roles` equals `hm3_roles(candidate, tier0_best_choice)`
    (4 roles × 8 targets: tier0, rf_genus, xgb_genus, fusion).
  - Every per-target H-M3 `r2` row's `vs` covers exactly that target's role models. Each entry carries the right
    `role` and `holm_m` = 16.
  - `hgeo_targets_passing`: `holm.m` = 8, with 8 GEO decision rows.
  - The edge scenarios record the missing hypotheses in `hypotheses_not_scored` and `filled_as_not_rejected` for
    every role and unit, with m still 16:
    - grab_target_under_10: timeout/reserve log_doc;
    - event_without_rows: timeout/reserve do.
- **SSB family (ruling 3).**
  - Finite site and domain p are present for 14 of 16 H-M3 rows (the 2 descriptive) and 8 of 8 GEO rows in base,
    sparse_confirmatory_target, route_time_matched and geo_short_sensitivity.
  - grab_target_under_10 and event_without_rows have 12 of 14. These are the cases where ruling 3's recompute of
    `label_eligible` (m fixed at 14) would apply at the look.
- **Full hold raised** at 2026-12-15T06:49:56Z: the `RELEASED` lines are removed from `EDIT_HOLD_ACTIVE`.
  - `pin_impact` now refuses (rc=3) `microbe_final.py`, `geo_look.py` and `seed_rule.py`.
  - `microbe_code_pin.py` is in no scoring set, but it is a candidate artifact, so `verify_artifacts` covers it.
- **Writer dry run** (`microbe_write_freeze.py`, rc=0, nothing written). Hashes 20343b04… / 6f2c66da…, candidate
  9c8482e4…, data pins ok, artifacts ok, governing 31.
- **Commit.** HEAD `5d16f2a` already holds the candidate `9c8482e4…`, the harness `14c19dac…` and E92. This
  entry needs one more commit before the freeze.

### E94 — the ruling-3 recompute written before the freeze; tests; sent for review (logged 2026-12-15T06:54:02Z)

- **Lead.** `--reuse-candidate` is ACCEPTED. The ruling-3 recompute must exist before the freeze, because a method
  chosen after seeing test p-values is not allowed.
- **`scripts/eval/microbe_ssb_label_eligible.py`** (new; in no scoring set; sha256
  `221001c528268b51cafd1fddc93497c2ace7d8898324d98a69aeb4fbebde42ed`).
  - It reads only the look's per-target `r2` decision rows: `M3/test/{timeout,reserve}` and `M3/test/geo`.
  - From those rows it reads only these fields: `vs_strongest_simple_baseline` (`p_site`, `p_domain`, `diff`),
    `passes_all_refs`, `b4_seeds.pass` and the scorer's `label_eligible`.
  - The families are fixed by the protocol: H-M3 has 14 keys (2 routes × the targets outside
    `seed_rule.DESCRIPTIVE`) and H-GEO has 8.
  - Holm runs per unit with `holm_bonferroni` at α = 0.05. A missing row or a non-finite p enters at 1.
  - The rule is `label_eligible` = passes_all_refs AND SSB holm_both (fixed m, diff > 0) AND b4 pass.
  - Refusals: duplicate decision rows, rows from two freezes, no rows, and a second row for the same look and freeze.
  - Output: one row, `label_eligible_ssb_m_fixed`, split `<look>/ssb_m_fixed`, inside TrainingRun. It cites
    ruling row `190e5cf3ed91` and the ruling file, and records the scorer's values and every difference.
    `--dry-run` logs nothing.
- **`tests/test_microbe_ssb_label_eligible.py`** (new; sha256 `eb5f9ebcfb8f4b58bf6069a00317b40d2a6fd360dc0667faea1b1c8f5df6b205`).
  11 of 11 pass and none are skipped.
  - Synthetic rows:
    - p = 0.004 on 12 of 14 is not rejected at m = 14, although it would be at m = 12, and 0.0035 is rejected;
    - NaN enters at 1;
    - the rule still needs refs, B4 and diff > 0;
    - descriptive targets are outside the family;
    - the refusals hold;
    - `main` logs one row, opens no data file and refuses a second row.
  - Sandbox `20261215T044112Z`:
    - **base** equals the scorer, both in `label_eligible` and in the per-hypothesis SSB `holm_both`;
    - **grab_target_under_10** and **event_without_rows** equal an independent Holm at m = 14 over the logged p
      (12 finite), and the filled keys are exactly the missing log_doc and do pairs.
  - **Mutation check.** With the fill to 1 removed (variable m), 5 tests fail.
  - On these rehearsal (development) data no hypothesis is eligible in any scenario, so the sandbox tests check
    agreement, not a change of outcome. The synthetic tests carry the fixed-m difference.
- The scoring hashes are unchanged: `20343b04…` / `6f2c66da…`.
- **Next.** The reviewer's quick check, then the lead's stamp. The script sha goes into the FREEZE through
  `--pending-resolved`.

### E95 — review PASS WITH FIXES on the ruling-3 recompute; F-a, F-b and F-c applied (logged 2026-12-15T06:56:49Z)

- **Reviewer (a1aa64feeb8b6793f).** Items (a) to (e) hold. There is one must-fix, F-a, and two test-strength fixes,
  F-b and F-c.
- **F-a.** `--out-registry` is removed, so the script writes only to the registry it read; a sandbox's row cannot
  reach the project registry. On the project registry, a non-dry run also needs two things:
  - the decision rows' `freeze_sha256` equals the sha256 of `FREEZE_microbe.json`;
  - the look's `SCORED.json` exists.
  New test `test_f_a_…`: `--out-registry` is refused, and a project-registry run without the written FREEZE is
  refused and writes nothing.
- **F-b.** New `test_f_b_…`: a complete family with mixed p (some rejected, some not, a negative diff, a failed
  B4). The fixed-m result equals `holm_bonferroni` over the same finite p, per hypothesis and unit, and the test
  asserts that the case discriminates (0 < rejections < 14).
- **F-c.** New `test_f_c_…`: two rows are present with NaN p, at p = 0.004. Nothing is rejected at m = 14. A
  mutant that drops NaN but fills only missing rows fails this test and the older NaN test.
- **Not changed.** `--look M3/test_b` refuses, because the scorer's splits are `M3/test/…`. This is to be
  settled before Test-B.
- **Tests:** 14 of 14 pass.
- **New sha256s:**
  - script `f53caf63cf52dc3084a110523c91ed0341041594b9e9fb3770e6a4a554235292`
  - tests `fee91c99f8ceb95ed5e259afb8641651cb0bd9432f898825795bb8f0f7ee4e47`
- **Scoring hashes:** unchanged, `20343b04…` / `6f2c66da…`.

### E96 — re-check PASS on the ruling-3 recompute (logged 2026-12-15T06:57:55Z)

- **Reviewer (a1aa64feeb8b6793f).** PASS: F-a, F-b and F-c are closed.
  - Reviewed shas: script `f53caf63…`, tests `fee91c99…`.
  - The reviewer's mutants fail: the NaN-drop mutant fails `test_f_c`, and an always-False `label_eligible`
    fails `test_f_b`.
  - Tests: 14 of 14 pass.
  - The scoring hashes are still `20343b04` / `6f2c66da`.
- **Minor, non-blocking, not changed** (so that the reviewed sha holds):
  - there is no test for a written FREEZE without `SCORED.json`;
  - a hard link to the project registry would bypass the `resolve()` check.
- **Not changed:** the Test-B split naming, to be settled before Test-B.
- **Next.** The lead stamps the script, then the FREEZE. `--pending-resolved` carries the script sha
  `f53caf63cf52dc3084a110523c91ed0341041594b9e9fb3770e6a4a554235292`.

### E97 — GO for the NEON look; 30-minute notice; launcher approved (logged 2026-12-15T07:00:30Z)

- **Lead's go.** Row `b88630f7f84a`.
  - SSB recompute stamp: `94a21e552902` (`f53caf63`).
  - `FREEZE_microbe.json`: `2bd287d246f5f8446f6dea11917d20baad570566e512402a8819531e49e32df0`, 0444.
  - HEAD: `8e0631b`.
- **30-minute notice** given at 2026-12-15T07:00:11Z. Start no earlier than 07:31Z.
- **Launcher** `round3/look_neon.sh` (sha `4f57a6586262…`).
  - It runs `microbe_final.py --look M3/test` once, CPU only, 4 threads, nice 10.
  - It has no `timeout` wrapper.
  - Before the claim, the watchdog stops the run at 6 h or below 65 GB.
  - After the claim, it only writes a WARNING. A signal there would abort the look.
- The lead **APPROVED** this design. Reports are due at the claim, the seal and scored.
- The lead also asked for an immediate report if free disk nears 65 GB after the claim.

### E98 — the NEON look M3/test is SCORED (logged 2026-12-15T12:06:56Z)

**From command output** (`round3/look_neon.status`, `look_neon.log`, `test_looks/M3_test`).
- Begun 2026-12-15T07:31:20Z; claimed 09:53:52Z; sealed 11:49:37Z; scored 12:03:41Z; `look end rc=0` 12:03:54Z.
- Free disk went 71 -> 68 GB, always above the 65 GB guard. No WARNING line was written.
- `TEST_LOOK.json`: freeze `2bd287d2…`, code `20343b04…`, pid 1189215; row `2ad3cd9c237c`.
- `PREDICTIONS_SAVED.json`: 95 files, `sha256sums e41c937b…`; row `c4add342ba68` (value 95).
- `SCORED.json` written. There is no `scoring_refused` row.
- 88 registry rows carry experiment `M3/test`, including the recompute row below.

**H-M3** (row `5f58860104db`, value 0; `pass` false; by_route timeout 0, reserve 0).
- Holm by ROLE with m = 16, roles for all 8 targets. 15 of 16 hypotheses scored.
- `hypotheses_not_scored`: `reserve|log_chla`, because the reserve holdout has fewer than 10 finite labels
  (`microbe_final.py` skips a target below 10). It is filled as not rejected for all four roles at both units, and
  m stays 16.
- Every hypothesis fails the intersection–union over roles: `passed` is false for all 15 scored.
- `hm3_label_eligible` row `c92c5b920e4a`, value 0, eligible [].
- Nothing was withheld for non-finite values: `targets_not_logged`, `sensitivity_not_estimable` and
  `sensitivity_failed` are all empty.

**H-GEO** (row `a6053a974623`, value 1; `hgeo_pass` false, which needs ≥ 2).
- Holm by role with m = 8, nothing filled, no target unscored.
- `log_dic` passes both roles (tier0 vs global_mean and genus vs xgb_clr_tuned, p = 0 at both units), R² 0.798
  (CI 0.696–0.865, n 211).
- Its B4 fails: by_ref genus pass false (max_p 0.014) and strongest_simple_baseline pass false
  (min_diff −0.0528). So `label_eligible` is [].
- The reserve route is descriptive by amendment §7.4 and was not predicted.

**Events** (row `bacdf55cdcd1`, value 1; timeout route).
- One claim: E4a vs rf_clr, ΔBrier −0.00434 (CI −0.00727 to −0.00104), status inferential.
- E1_do5, E1a_grab, E2c, E3a_turb and E5b are descriptive or unclaimed. `rows_not_logged` is empty.

**SSB recompute** (stamp `94a21e552902`, script `f53caf63…`), run because an entry is missing.
- Dry run first, then the real run at 12:05:53Z. Row **`6bffc82ddfaa`**, metric
  `label_eligible_ssb_m_fixed`, value 0, split `M3/test/ssb_m_fixed`, citing ruling `190e5cf3ed91` and freeze
  `2bd287d2…`.
- H-M3 is incomplete: `reserve|log_chla` enters at p = 1 at both units, m = 14.
- H-GEO is complete, m = 8.
- `eligible` [] in both families, equal to the scorer's, `differs_from_scorer` [].

### E99 — England pre-claim case registered; England stays HELD on M3's own reading (logged 2026-12-15T12:16:13Z)

**Lead.** NEON is verified and closed with no label. England is HELD and must not be claimed. The lead asked for
four things before any go, computed and registered before any England value is read.

**1. The binding MDE against the committed effect** — `scripts/eval/microbe_ea_mde_case.py` (new, in no scoring
set, sha256 `11888b8785dee496ab8f0a6cb018792bce9cfdbd63905406e014d4f148b93d26`).
- It reads only: deviations 02 §0 (stamped `3df99e7999f8`, sha `dc25373c1f51…` checked on disk), §4.2's
  determinand-to-head map, §4.3's comparator roles, the NEON development Spearman rows
  (`microbe_phase1_cv` for the primary heads, `microbe_arch_v2_cv` for GEO, split `neon_dev/lodo_cv`) and the
  spent `M3/test` rows. No England label, prediction or count.
- Its rows are experiment `microbe_round3/ea_precase`, split `neon_dev/ea_mde`, outside
  `testlook_ea.TEST_EXPERIMENTS` and `SPLIT_PREFIXES`, so no England look row exists.
- **§0's table reproduces** from its own formulas: MDE(Δρ) at r = 0.8 is 0.09, 0.12, 0.17, 0.23 for ICC 0.02,
  0.05, 0.10, 0.20, and at r = 0.5 it is 0.14, 0.20, 0.27, 0.37. The ρ-against-zero column comes out 0.14, 0.20,
  0.27, 0.37 against the stamped 0.14, 0.21, 0.28, 0.38, a rounding difference of ≤ 0.01 from the normal
  quantile.
- **Committed effect** (the development margin over the STRONGEST comparator in the binding role; the claim needs
  Δρ > 0 against every role):

  | determinand | head | binding role | margin | ρ(M\*) |
  |---|---|---|---|---|
  | TP | log_tp | xgb_genus | +0.0264 | 0.5766 |
  | DOC | log_doc | xgb_genus | +0.0216 | 0.6630 |
  | Conductivity | log_sc | xgb_genus | +0.0147 | 0.8978 |
  | DO | do | tier0_ridge_doy | −0.0164 | 0.6577 |
  | pH | ph | xgb_genus | −0.0296 | 0.7149 |
  | Chloride | log_cl | xgb_genus | −0.0685 | 0.4341 |
  | DO_sat | do_sat | rf_genus | +0.0190 | 0.2788 |
  | Ammoniacal_N | log_nh4 | xgb_genus | −0.0418 | 0.5537 |
  | TN_oxidised | log_no3 | tier0_ridge_doy | +0.0012 | 0.5112 |

- **Verdict: 0 of 9 determinands attainable at any ICC in the stamped grid** (summary row `cf595084bb18`,
  value 0; nine margin rows). The best case needs Δρ > 0.09; the largest committed margin is +0.026.

**2. Position per role and per target.** England has no development or validation set by design (no EA row enters
any fit; ruling I-01). The nearest evidence is NEON development, in the table above, beside the spent NEON look:
every head failed the intersection–union over roles, at most one role of 4 (primary) or 2 (GEO) rejected, and B4
failed on every head. Development already put the margin over the published genus recipe inside ±0.07; the look
confirmed it is not separable on NEON's own holdout.

**3. NEON's failure and England's pins** — checked from the files, not memory.
- England pin `028af755c1c1`: all **61 of 61** pinned files hash as pinned, 0 mismatches.
- `testlook_ea.scoring_code_sha256()` recomputes to
  `6f2c66da393fbad8e8ce8999fa431dbe3dc916ab988a7efeb7b79500a7a5f68b`, as stamped.
- The F-1 edits touched `geo_look.py` and `seed_rule.py`, which the England **glob** includes, but neither is in
  the 61 pinned files and neither is in England's import closure (43 modules from
  `microbe_ea_final.py`, `testlook_ea.py` and `download_ea_biofilm.py`). So the England scorer's behaviour is
  untouched; only its directory hash moved, which the lead re-stamped.

**4. Cost.** §5 of deviations 02 has not started, so nothing of England exists yet to score.
- Read stream about 7 h, bound 10.5 h, one job, CPU. `download_ea_biofilm.py` deletes each FASTQ immediately,
  caps stored data at 5 GB and refuses to start a run below 65 GB free.
- Unit table and EA genus mapping under 1 h; predictions on about 1,620 samples in minutes.
- **Not sized:** the EA-form fits on NEON development, of which the Warren recipe at its published budget is the
  heaviest item and needs its own declared bound (§5.6) before anything starts.
- Processed parts are about 90 MB at 56 KB per run; kept data under 1 GB.
- Present state: `processed/ea_biofilm/_parts` holds the five parts of 2026-11-10, `raw/ea_biofilm/_stream` is
  empty, and there is no `microbe_ea_counts.json`, no `microbe_ea_ids.json` and no `FREEZE_microbe_ea.json`.

**M3's recommendation: hold England unread.** Under the stamped rules no comparative label is attainable from the
committed effect, and the ICC bound could only make it worse.

### E100 — England hold stamped; the approved rehearsal folders moved and verified (logged 2026-12-15T13:55:12Z)

- **Lead determination stamped:** row `fbe3389237f2`,
  `docs/preregistration/microbe_round3_lead_determination_england_hold_20261215.md`, 0444, sha256
  `8b4e46fa4a382dd7e380cb9dfbc7d4c9cfd5f14429296a9b5f4443c80d8e1a9a` (checked on disk). England is HELD because
  the stamped design cannot detect the committed effect, not because it would fail and not on cost.
- **Round-3 reporting for M3:** no label on either unit. NEON reports its numbers with the intersection–union
  design stated; England is reported as held and unread, citing `fbe3389237f2`. No SOTA or first-in-class
  wording anywhere in M3's round-3 output.
- **Disk, as approved.** Copied first to `/shared/data03/bcheng/sentinel_microbe_r3_look_rehearsal/`, verified,
  then the sources were removed:

  | folder | files | tree sha256 (prefix) | result |
  |---|---|---|---|
  | 20261214T231539Z | 346 | `307aced8491bbf0a` | VERIFIED, source removed |
  | 20261215T000615Z | 693 | `48013163b886a4ef` | VERIFIED, source removed |
  | 20261214T210739Z | 305 | `b564c7fea850d273` | VERIFIED, source removed |

  The tree hash is the sha256 of the sorted per-file `sha256sum` listing; source and destination matched on both
  the hash and the file count for all three.
- **Kept in place:** `round3/look_rehearsal/20261215T044112Z` (62 MB). The suite still passes 14 of 14 with no
  skips after the move, so the three sandbox-backed tests still have their folder.
- **Untouched:** `prefit` (15 GB, pinned as `prefit.dir`), `test_looks/M3_test`, `cv`, `cv_archv2`,
  `logs`, `r3a` and `uni_keys.pkl`.
- Free disk is 68 GB, unchanged at this scale, as stated beforehand.
