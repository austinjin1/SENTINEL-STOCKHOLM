# Independent re-check: M5 SENTINEL-Biota round 3, code-pin entry addendum_18a

**Date:** 2026-12-08, 20:14–20:31 EST (times from `date` on the host). File dated 2026-12-09, as requested.

**Reviewer:** the independent reviewer of the addenda 10–15 review and of the addendum_17–18 re-checks.

**Method:**
- Read-only: only this file was written. No registry row was written and nothing was fitted.
- Tests and mutations ran in scratch copies (`tree18a`, `tree18a.mut`) under the CPU rule: 4 threads, `nice -n 15`,
  one run at a time.
- No French label value was read.

**Entry:**
- sha256 `396f2d6f08dedcc6b1ab0bc036e34a9ea69d193e5a8ad0fb1f2c9a86d2e7c9c3`, row `9b6393604df9` (01:13:40Z), 248 files.
- `extra.files` equals the table and `codepin_sha256` equals the entry's hash. `pre_review` is true.
- At 20:31, all 248 pins match.

**Changes against addendum_18:**
- the French runner and `ftrack.py`;
- three test files: the runner fixture, the MEMLM fixture with its `choose-form` test, and the addendum_17 test;
- added: `test_bioassess_r3_a18a.py`, the registrar and governance documents (B13, B13a, the lead's test-artefact
  note, the addendum_18 entry, the addendum_18 re-check).

The pinned runner is exactly the 19:52 in-place edit that the addendum_18 re-check reported, with nothing else
added.

## Verdict: **PASS**

Both conditions of the addendum_18 re-check are met. No candidate number exists, and no table, plan or decision file
has been written.

## 1. Condition 1: the `@nrsa` refit pool

**The code is correct.**
- `oof_pool` gives an `@nrsa` member's out-of-fold refit the fold's UK training rows plus the F-Z pool option's NRSA
  rows. That is the pool of its stored predictions (`pool_and_test`).
- Other members keep the UK pool.
- The NRSA rows are taken from `training_ids(…, extra=("nrsa",))` and pass `assert_fit_ids` with that option.
- They are added only when the spec names an `@nrsa` member, on F-Z.
- They are never held out, never scored, and never form a pseudo-region fold. The held-out rows, the residual rows and
  the folds stay UK rows.

**The test checks the actual refit pools.**
- `test_a18a_nrsa_member_is_refitted_out_of_fold_on_uk_plus_nrsa` uses a toy with 30 NRSA rows.
- The `@nrsa` member's pools must contain every NRSA row and nothing outside UK + NRSA.
- The other members' pools must contain no NRSA row.

**Coverage.**
- Reverting the runner to addendum_18 makes the test fail.
- Mutations R1 (`oof_pool` ignores NRSA) and R2 (no NRSA rows collected) are both caught.

## 2. Condition 2: R18-1, no test writes into the real registry

**The guard.**
- `ftrack.pre_review_extra`, the source of every M5-F row's code pin, refuses the all-`f` test pin unless
  `paths.REGISTRY_PATH` points away from the repository registry. The repository path is fixed at import.
- `registry.log_result` resolves `paths.REGISTRY_PATH` when it is called, so a sandboxed test really writes to its
  sandbox.

**The sandboxes.**
- The runner and MEMLM fixtures, and the addendum_17 MEMLM test, sandbox the registry in `tmp_path`.
- `test_choose_form_takes_the_stronger_form_by_its_own_score` patches `log_result` and checks its two D-4 rows.

**Coverage.**
- Reverting `ftrack.py` makes `test_a18a_r18_1_the_test_pin_is_refused_outside_a_sandbox` fail.
- Mutation R3 (guard removed) is caught.

**Leak check.** I ran the whole M5 suite (23 files) in the scratch copy, whose registry counts as the "real" one from
the guard's view.
- No new row was written: 2 rows before, 2 after. The 2 are inherited from the addendum_18 copy.
- This is the check that failed under addendum_18, which leaked two rows per run.

**The four test rows in the real registry.**
- `6e47c0fede64` and `cfbaca1789d8` (19:26:25 EST);
- `ec90591c31cf` and `b9689a9b719d` (19:55:02 EST, from a run that started before the finding reached M5).

They are superseded by the lead's rows `8aaf5d4b70a7`, `3a51c47be09c`, `38dc456d779c` and `78775d339044`.
`registry_frame()` hides all four. The raw append-only file still holds them, as it must. No row with the all-`f`
pin was added after the guard.

## 3. Process and switchover

**The in-place edit of 19:52:32 is recorded in the entry, with the lead's new rule.** No pinned file is changed in
the repository while runs are live. A change is staged, registered, installed at registration, then switched over.
The addendum_18 pin now fails on the five files that 18a changed, as it should.

**The live addendum_18 passes ran code loaded before the edit.**
- MEMLM M1's pass on F-A / G1 / NH4-N / `proportion` started 19:48:45. Its runner module was loaded at start.
- The 2a probe started 19:39:42.
- Neither uses `oof_pool`.

**The relaunch under 18a (20:14) cannot fit a cell twice.**
- `memlm_lanes_18` waits until no MEMLM `run` or `choose-form` process is live before it starts either lane. Its claim
  folder was cleared, so this wait is what protects the live cell.
- After the wait, the lane resumes the cell from its stored units: a unit whose output matches its inputs is skipped.
- `postg4_18` resumed the references at 20:16 (c1_F-A, pass 1) and stops after them.

## 4. B13 and B13a

- **B13:** pinned by `test_a18a_b13_…`. G6 uses #1, #2, #3, #4′.
- **B13a:** pinned by `test_a18a_b13a_…`.
  - The French F-Z G5 holds the five tuned variants.
  - The UK-design list holds the two `nocoords` ones.
  - Both match my addendum_18 re-check.
- **Still a requirement for the C-stage entry:** the look's per-target strongest comparator over the full French
  set, with its test.

## 5. Tests

- **New and changed test files on tree18a:** 32 passed.
- **Reverts:** each of the 2 changed source files, reverted to addendum_18, makes a new test fail. 2 of 2 covered.
- **Full pinned suite on tree18a:** 254 passed, 1 skipped and 1 failed (the stamp-row test).
  - The skip and the failure both need the real registry, which the scratch tree lacks. The failing test passes on
    the real registry.
  - That is M5's 256.
- **Single-fix mutations:** 3 of 3 caught (R1, R2, R3).
- **Leak check:** no registry row written by the whole suite.

**Still open (Low, in a later entry):**
- S3: G5's stale region-offset refusal is untested.
- S4: the rule that a candidates run writes no reference product is untested.
- M8: the ⌈4n/6⌉ scaling.

**Before the look:** C1–C6.
