# Handoff — M3 SENTINEL-Microbe (updated 2026-12-09T07:32:31Z by `date`; round 3)

## Status at 2026-12-09T07:32:31Z (log E79)

- **Stamped (row `83e32ddba4e0`):** NEON `52334f124db3` and England `028af755c1c1`. The scoring hashes are NEON `0aa7c626…` and England `201aa7d1…`.
- **No more pins on either scoring set** until both looks are scored, unless a review finds a blocker.
- **Next:**
  1. G finishes (148 of 209);
  2. `microbe_prefit_close.py` checks only, then `--close`;
  3. check both hashes, write the candidate (`code_pin_row` `52334f124db3`, `scoring_code_sha256` `0aa7c626…`) and touch `sentinel_runs/microbe/round3/EDIT_HOLD_ACTIVE` in the same command;
  4. the rehearsal;
  5. the freeze inputs;
  6. 30 minutes' notice before the claim.

## Status at 2026-12-09T05:33:39Z (newest first; logs E68–E76)

- **2026-12-09T07:07:21Z (E78): NEON pin `52334f124db3`** (the refusal audit row `scoring_refused`) and **England re-pin `028af755c1c1`** (the same `testlook.py`) were registered together and go to the reviewer for a quick-verify. Both supersede the stamped `0d9282d717af` (`83bba4cc1218`) and `3f283c380f95` (`ef8d1ef3cbfb`). The NEON candidate is written under `52334f124db3` once that pin is stamped.
- **2026-12-09T05:56:11Z (E77):** England pin **`3f283c380f95`** (the E-1 re-check never raises) supersedes `59cf14484b09` and goes to the reviewer for a quick-verify. **EDIT HOLD:** when the NEON candidate is written, create `sentinel_runs/microbe/round3/EDIT_HOLD_ACTIVE`. From then until BOTH looks are scored, none of the 68 NEON or 57 England scoring files may change (`pin_impact.py` exits 3).
- **England pins (earlier):** `82c9d633ba4f` is stamped (`ba0cc0fcbb15`). **`59cf14484b09`** (E-1, E-2, E-3) was registered
  at 05:33:15Z and goes to the reviewer for a quick-verify before the England FREEZE.
- **NEON order (unchanged):**
  1. G:timeout finishes (137 of 209 at its last job end; a background waiter watches the G launcher, pid 1688748);
  2. `microbe_prefit_close.py` with checks only, then `--close`;
  3. the candidate under `0d9282d717af`;
  4. the six-scenario rehearsal;
  5. the freeze inputs to the lead;
  6. 30 minutes' notice before the claim.
- **Scoring hashes are pins too (E75).**
  - The NEON scoring hash covers `sentinel/models/microbe/*.py` (that includes `testlook_ea.py`), configs, and
    more: 68 files.
  - From the NEON candidate to the NEON look, NONE of them may change.
  - Run `pin_impact.py` (session scratchpad) before every edit. It now reports both scoring hashes.
- **Post-look item:** remove the dead TabPFN branches (`baselines.py:291`, `v4mr.py:385`) at the first pin after the
  NEON look.
- **I-08:** still not runnable. Its files are unchanged.

## Status written between the `date` readings 2026-12-09T00:35:07Z and 00:35:54Z (log E67; time corrected, N-7)

- **I-05 review (FAIL) fixed. NEON pin `8f8499946f6a`** (registered 00:03:20Z, 45 files) goes to the same reviewer.
  - `bc91f7f24588` and `1aee8a9083b4` were registered only to keep the lanes running; they are not for review.
  - Tests on the final code: 20 + 32 passed.
  - On the `17109135a345` code, all 10 new tests fail. The scratch evidence is in
    `$SCRATCH/m3_i05_before/before.log`, where `$SCRATCH` is the session scratchpad.
  - Do NOT edit any NEON file until the re-check returns. If you must, re-register the pin before the next lane
    job start.
- **Event run re-queued** under `8f8499946f6a` (`events_queue.sh`, begun 00:24:35Z, waiting on the P chains
  651782 and 651783).
  - It counts only if the pin passes.
  - Run `microbe_event_maps.py` only after the verify PASS and after the run ends.
- **D6-2 re-fit:** P:timeout 57 of 57 bitwise; P:reserve running (18 of 57 bitwise at 00:30Z).
  - `prefit_g_now.sh` restarts when it ends.
- **DG-A** part a: 23 of 57 after job 7; job 8 started 23:39Z.
- **I-08** is still not runnable: no ids file and 0 `label_pinned` rows. Its files are unchanged (`feecbc87…`,
  `72e0e7f4…`).

## Status at 2026-12-08 23:25Z (newest first; log E66)

- **NEON pin `17109135a345`** (event track's frozen §5.2 climatology + maps writer + look scoring; candidate pins
  plan v2/seed_rule): 35 NEON tests pass; goes to the reviewer with the 24dd544db367 verify and I-05.
- **Event run QUEUED** (`sentinel_runs/microbe/round3/events_queue.sh`, status `events_queue.status`, log
  `events_run.log`): first free P slot. AFTER it ends and the verify holds, run
  `PYTHONPATH=. python -B scripts/eval/microbe_event_maps.py` once (writes `microbe_event_maps.json`, 0444).
- **Candidate readiness:** pre-fit closure (P forests, G, D6 re-fit) → `microbe_prefit_close.py --close` →
  regenerate the candidate → its pending list should hold only lead items → report with command output.

## Status at 2026-12-08 22:58Z (log E65)

- **Stamps:** NEON `fdc37cc47896` and `29a1496307bc` (row `588e071a842c`); England `889ac6dba6e1` (row `8bfb23e3f7d6`).
- **I-08 is APPROVED** (row `4a7c09ae277c`; one run; files `feecbc87…`/`72e0e7f4…`) but **NOT RUN**: no ids file, no
  `label_pinned` row (and before those: read stream, EA-3 loss row, G-A1/G-A2, NEON FREEZE, England inputs/core).
  Do NOT run it until `microbe_ea_ids.json` and exactly one `label_pinned` row exist. Do NOT edit `counts.py` or
  `microbe_ea_counts_only.py`.
- **Next England pin:** Z-1..Z-6 of the dev06 re-check (see E65).
- D6-2 re-fit running (bitwise so far); DG-A part a 20/57.

## Status at 2026-12-08 22:05Z (log E64)

- **Deviations 06 stamped** (rulings D6-1..D6-4, row `591811d53920`). NEON pin **`29a1496307bc`** (one pin: the
  look's plan in `seed_rule.py`, the candidate without TabPFN, supersession with the B-4 check, N-1 GEO test, N-6
  note) goes to the NEON reviewer.
- **D6-2 re-fit RUNNING / QUEUED** in the third slot: `sentinel_runs/microbe/round3/prefit_d6_now.sh` (status
  `prefit_d6.status`, log `prefit_d6.log`). It waits for the G job, writes plan v2, then supersedes 114 P units of
  `xgb_v4clr_context`, then restarts `prefit_g_now.sh`. If it stops with a refusal, report to the lead (D6-2).
- England pin `889ac6dba6e1` is with the reviewer. I-08 waits for its PASS and the lead's approval.
- NEON pins 42b79eca904d and cdd7cd0b6970 are stamped (`828329139585`); fdc37cc47896 follows its review timing.
- DG-A: carry on (projection 11.33).

## Status at 2026-12-08 21:40Z (log E63)

- **DG-A running** (part a 16/57 after job 5). D4-3 checkpoint 15.02 (row `7675c6a3c520`); re-projection 11.33
  (row `3b8f2df8e915`). Score part a by hand when 57/57; part b after all 19 domains.
- **No TabPFN, rev1** (row `646092e919b2`): the safeguard is withdrawn and no target is demoted.
  - Replacement baselines (row `7288aa7bf8bf`): log_doc and log_no3 → `xgb_v4clr_context`.
  - Deviations 06 is PROPOSED (needs the stamp).
  - The England code is done; the next England pin goes to the reviewer once its tests pass.
- **NEON rev1 plan** (deviations 06 §3): WAITS for the lead's ruling.
  - Move the look's descriptive list to `seed_rule.py` (`("log_tn",)`), with `prefit_extra.py` untouched.
  - Regenerate the candidate without TabPFN in PARITY.
  - Supersede and re-fit the 114 P `xgb_v4clr_context` extra units with targets [log_doc, log_no3, log_chla].
  - Add Y-verify's N-1 (a GEO test for rehearse_writers) and N-6 (a note on the B-4 bound's headroom near zero).
- **NEON pins PASS** (Y-1 verify): records for the lead's stamp are under `docs/preregistration/microbe_code_pins/`
  (42b79eca904d, cdd7cd0b6970, fdc37cc47896).
- I-08 counts-only: only after the next England pin's PASS and the lead's approval.

## Status at 2026-12-08 13:00Z (log E62)

- **DG-A RUNNING** since 12:49:10Z in its own slot (`sentinel_runs/microbe/round3/r3a_dga_slot.sh`, status
  `r3a_dga.status`, log `r3a_dga.log`; launch record row `6c62309f7d6c`).
  - The D4-3 checkpoint runs after the first job and stops the slot above 30. If it stops, report to the lead.
  - Score each part by hand once complete: `python -B scripts/train/microbe_r3_dga.py --part a --score --review
    docs/preregistration/reviews/microbe_r3a_recheck_review_20261208.md`. Part b is scored only when all 19
    domains are complete.
- **Third slot:** the G:timeout pre-fit chain (`prefit_g_now.sh`; load guard 60/80). The extras are all done;
  queue2 was stopped. The P chains continue.
- **NEON pin `fdc37cc47896`** (B-1..B-5 + Y-1) goes to the NEON reviewer. **England pin `962f5f4cc605`** is under
  re-check: do NOT edit England files until its verdict.
- **Then: no-TabPFN England change** (deviations 05, PROPOSED, needs the stamp).
  - `plan.lists` drops a TabPFN strongest simple baseline and marks its head descriptive: log_doc and log_no3 (the
    registered head).
  - `_fittable` excludes `M.TABPFN`; `microbe_ea_predict` drops `tabpfn_pin.verify`; `tabpfn_pin` leaves
    `FIT_MODULES`; the scorer adds the safeguard sentence.
  - Then a new England pin.
- I-08 counts-only: only after the England PASS AND the lead's explicit approval.

## Status at 2026-12-08 07:15Z (log E59)

**Lead order (07:00Z):** 1. R3-A fixes F1–F16 + DG-A re-sizing report; 2. NEON B-1..B-5 (review
`microbe_neon_delta_review_20261208.md`, PASS WITH FIXES; the cache bug is EXCLUDED on the NEON side; do NOT edit
features.py/baselines.py before the look); 3. England X-1..X-4 (re-check `microbe_ea_fixes_recheck_20261208.md`;
X-1 before the counts-only script runs). Each set under its own pin, then a static re-check by the same reviewer.

**R3-A (done, log E59):** fixes F1–F16 with tests (64 passed); every new test fails on the old pin (record
`sentinel_runs/microbe/r3a/review_fixes/failbefore_742af654ad9f.log`; F1: 8 of 54 outputs differ on the old code).
Deviations 04 (`docs/preregistration/microbe_round3_deviations_04.md`: N1–N3, F12, F1/F2/F9/F15 notes) is
PROPOSED and must be stamped before DG-A. **New R3-A code pin `1d912b75f92b`** (an intermediate `0aa0cc1c74a8` was never sent; R3-A no
longer imports `prefit_look.py`). Prep v2 ran (row `5da4d464a01e`, outputs byte-identical to v1; v1 superseded,
`prep/SUPERSEDED_v1.txt`). E9 is in `microbe_ea/design.py`, so the
England pin `7fd106a8af3b` is stale for that file; the next England pin (X-1..X-4) covers it.
**DG-A must NOT run** until: the re-check PASSes naming `1d912b75f92b`, deviations 04 is stamped, and the lead has
ruled on the DG-A size (DG-3). The cost measurement (`scripts/train/microbe_r3_cost.py`, label-free) runs in the
third slot (`r3a_cost_now.sh`), which then restarts `prefit_extra_now.sh` (extra P:timeout is 190/190).

**DG-A cost (log E60, row `f1c380bec5eb`):** 11.4 job-hours at 21 epochs per g_θ fit, 36.2 at 200; options sent
to the lead (DG-3). **NEON B-1..B-5 (log E60):** done with failing-before tests
(`sentinel_runs/microbe/round3/neon_bfix_failbefore_42b79eca904d.log`). **NEON pin `cdd7cd0b6970`** (26 tests
passed) goes to the same reviewer for a static re-check. The extra-slot chain restarted 07:51Z (P:reserve extra).
**Lead rulings D4-1..D4-5 (row `31f52418ff46`):** deviations 04 stamped; DG-A option A (200 epochs; checkpoint after
the first job, stop above 30); DG-A gets a 4th CPU slot (nice 10, 4 threads, load < 60, pause > 80) and starts only
after a PASS re-check of `1d912b75f92b` (commissioned). Launcher READY, NOT STARTED:
`cd sentinel_runs/microbe/round3 && setsid nohup ./r3a_dga_slot.sh docs/preregistration/reviews/<PASS review>.md &`
(checkpoint script `scripts/eval/microbe_r3_reproject.py`; score each part by hand when complete).
**England X-1..X-4 + E9 done (log E61): England pin `962f5f4cc605`** (105 tests passed) goes to the reviewer for a
static re-check. The count-only script has NOT run (it needs the lead's approval reference).

## Status at 2026-12-08 05:35Z (log E48–E52)

**The lead's order of 2026-12-08:**
1. **NEON B4:** the per-seed predictions are sealed and the seed rule runs in both scorers (`seed_rule.py`), with the
   end-to-end test `tests/test_microbe_ssb_scoring.py`. Then the NEON code pin, whose row goes to the lead for the
   delta review. **No edits to the delta files during that review:** `prefit_extra.py`, `microbe_prefit_extra.py`,
   `prefit_look.py`, `microbe_final.py`, `geo_look.py`, the candidate writer, `microbe_prefit_close.py` and
   `seed_rule.py`.
2. **R3-A**, in `sentinel/models/microbe_r3/`. Done: `hamming`, `embed`, `gates` (+ script), `residual`,
   `nn_tables`, `seqbin`, with tests. Still to write: DG-A, the England run script and the code-pin entry.
3. **England fixes E1–E13** (review `docs/preregistration/reviews/microbe_ea_driver_review_20261208.md`; rulings
   `microbe_ea_lead_rulings_20261208.md`, row `78f32c5520b5`), each with a failing-before test and its own code pin,
   before the EA freeze.

Deviations 02 is stamped (`e38bb0cf8347`). The 13-baseline pre-fit may run, in a third slot while the 5-min load is
below 60 (`prefit_extra_now.sh`; it stops above 80).

**England code pin `7fd106a8af3b` (log E58): E1–E8 and E10–E13 are done and tested (29 + 17 passed). They wait
for the reviewer's static re-check. E9 is next, after the R3-A review.**
**England fixes, status (2026-12-08 06:30Z).** Written: E1, E2, E3, E5, E6, E7, E8, E10, E11 and E12, plus E4
(`microbe_ea_predict.py`, `look.write_predictions`/`verify_predictions`; the look copies the pinned predictions
and seals them). E13 is logged (E57). E9 waits for the R3-A review. The England code-pin entry comes after the
tests pass. The NEON code pin is now `42b79eca904d`: the stream script gained per-run stats for E10
(`21f4218a…` → `72611621…`); no fit module changed.
**England fixes E1–E13: the work plan.** Sources: review `docs/preregistration/reviews/microbe_ea_driver_review_20261208.md` and rulings `microbe_ea_lead_rulings_20261208.md`. Each fix gets a failing-before test; all go under a NEW England code-pin row, then the same reviewer re-checks them. Two files are frozen while the R3-A review runs (pin `742af654ad9f`): `microbe_ea/design.py` and `rdp.py`. So **E9 waits** for that review.

| Fix | What to do | Where |
|---|---|---|
| E1 | The every-seed rule: a cluster Δρ test per (candidate seed, comparator seed); Holm per (comparator, seed pair) over the family; Δρ > 0 and CI > 0 in every pair. It replaces `seeds_all_above`. | `scoring.py` |
| E2 | GEO heads get both genus-CLR learners. Simplest: all four of `rf_clr`, `rf_clr_tuned`, `xgb_clr`, `xgb_clr_tuned`, declared as a tightening. | `plan.py` |
| E3 | Done: `microbe_ea/tabpfn_pin.py` (2.2.1; checkpoint 44,390,977 B, sha `2ab5a07d…`; vendored shim). Wire `models.predict_tabpfn` to it, passing `model_path`; add it to the EA code pin; verify before prediction. | `models.py` |
| E4 | New pre-claim step, `scripts/eval/microbe_ea_predict.py`: predict EVERY model (TabPFN on GPU) on England, write the predictions and per-seed files with a sha256 manifest, pinned in the EA freeze. The look verifies them, copies them, seals and scores. Also the per-sample OOV share (EA-1). | `look.py`, `microbe_ea_final.py` |
| E5 | `check_freeze`: candidates equal to the ids file's lists, comparators a superset. `check_states`: seed sets per `models.stochastic`. | `microbe_ea_final.py` |
| E6 | The FREEZE names the `code_pin_ea` row. Every unit's pin hashes the fit modules to the current files. Lock and closed state in the England pre-fit. | `microbe_ea_prefit.py`, `look.py` |
| E7 | Label-download script (size, md5, sha256, `label_pinned` row) and the I-08 count-only script (`counts_only` row, units E16). `check_freeze` recomputes the §4.5 decisions from the pinned counts. | new scripts |
| E8 | Correct the docstring at `models.py:11-12` (OOV pooled into "other"). | `models.py` |
| E9 | The majority vote counts "unassigned" as a category. **After the R3-A review.** | `design.py:46` |
| E10 | Declare and report the per-sample 150-bp loss (singleton 230-bp reads / passing reads). The stream must keep per-run stats across passes: today `run_stats_this_pass.parquet` is overwritten, so re-pin both pins. If the median is above 5 %, report to the lead. | stream script |
| E11 | Catch `BaseException` after the seal, and install the SIGTERM handler. | `microbe_ea_final.py` |
| E12 | A test that the driver refuses without `-I`. | test |
| E13 | A log line on the download pin change (see E48). | log |

**R3-A code pin `742af654ad9f` (log E55).** The prep and DG-A driver are written. NOTHING of R3-A is run: DG-A
waits for the R3-A code review. The budget has two lines (MB-1 to MB-3). Next: the England fixes E1–E13.
**DG rulings (row `ab77d61a2861`).** DG-2: the budget is in six-thread job-hours, (user + sys)/6
(`microbe_r3/budget.py`; the ledger enforces 35). DG-3: sized in E54 as about 10.9 + 20.8·c, where c is the number
of confirmatory added heads at the ids freeze. **No R3-A compute until the lead rules on the Warren share.**
**DG-A design: APPROVED by the lead (nested 5-fold anchor cross-fit, XGB seed 0).** Deviations 03
(`docs/preregistration/microbe_round3_deviations_03.md`, `60cfae4f…`) awaits the stamp before DG-A runs.
`dga.py` and its tests are written (log E53). Next: the prep script (clusters, PCA, φ), the DG-A driver, the R3-A
code pin and its review. Superseded question, kept for the record:
**R3-A, open design question for the lead: DG-A residual targets.** The residual is trained on the anchor's LODO
out-of-fold residuals. Inside the DG-A simulation, the dev OOF residuals of a training row came from anchors that saw
the held-out domain, so using them would leak. Proposal (B): a nested 5-fold, domain-grouped anchor OOF per
(outer fold, draw), XGB seed 0 for the targets; about 15 CPU-h for DG-A, against the ~10 h of amendment §3.8. Ask
before writing DG-A. The NEON pre-fit's per-domain M* states serve DG-A (b), the case with no removal.


**F16 option 2 (lead ruling).**
- Deviations 02 (`docs/preregistration/microbe_round3_deviations_02.md`, `092df867…`) awaits the lead's stamp before
  the FREEZE.
- The 13-baseline pre-fit is written: `prefit_extra.py`, `microbe_prefit_extra.py` and the scoring in
  `microbe_final.py`/`geo_look.py`. It needs a re-review of the NEON path.
- It is queued by `sentinel_runs/microbe/round3/prefit_queue2.sh`: after the first P chain, then G. Its driver
  refuses before the stamp.
- The England driver is under independent review: **do not edit** `sentinel/models/microbe_ea/`,
  `scripts/eval/microbe_ea_*.py` or `tests/test_microbe_ea_*.py` until it is back.

**After the pre-fit:** R6 closed record → regenerate the candidate → commit/push (user's standing OK; the lead
commits) → the lead's FREEZE.


**NEON-path review.** PASS WITH FIXES. Fixes R1–R8 are written (log E49):
- `sentinel/models/microbe/prefit_look.py` and `scripts/eval/microbe_prefit_close.py` are new;
- edited: `microbe_final.py`, `geo_look.py`, `microbe_prefit.py`, the candidate writer and `microbe_code_pin.py`;
- `prefit.py` is unchanged;
- tests: 9 + 31 passed.

**Before the FREEZE:**
1. The pre-fit finishes.
2. Regenerate the candidate.
3. Run `nice -n 10 python -B scripts/eval/microbe_prefit_close.py --close` once, so the candidate gets its `prefit`
   block.
4. Lead decision F16 (strongest simple baselines on NEON: pre-fit paths, or a descriptive look recorded before the
   FREEZE).

**Pre-fit running under the host CPU rules.** nice 10; 4 threads; M3 at most 2 jobs; pytest at nice 15, one
targeted run at a time.
- `sentinel_runs/microbe/round3/prefit_queue.sh` (began 04:57Z) runs `prefit_chain.sh` for P:timeout and P:reserve.
  G:timeout takes the first free slot.
- Status: `prefit_*.status`; queue log: `prefit_queue.log`.
- About 4 days of wall time remain.
- The old lanes and the watcher are stopped.

**Code pins (P3-1).** NEON: `9366f8852a47` (latest). England: `scripts/eval/microbe_ea_code_pin.py`
(`microbe_round3/code_pin_ea`); not yet registered, so register it before the first England fit.

**England driver, written:**
- `sentinel/models/microbe_ea/`: `design`, `models`, `plan`, `store`, `look`, `warren`, `rdp`, `scoring`, `labels`,
  `power`;
- scripts `microbe_ea_prefit.py` (stages inputs → core → search → warren), `microbe_ea_rdp.py`, `microbe_ea_ids.py`
  and `microbe_ea_final.py`;
- tests `tests/test_microbe_ea_*.py`.

England fits wait for the NEON FREEZE, the ids freeze for G-A1/G-A2 (R3-A, still to write), and the download floor is
fixed (E48). **The England driver is reviewable (log E50).** F16 is costed in E50 (a lead decision); H3 has a
full-NEON fit of every comparator in `plan.core_units` plus the Warren units. **Next: the R3-A code**
(`sentinel/models/microbe_r3/`; amendment §3; gates G-A1/G-A2 to `microbe_round3_gates`).


## Round 3 — where it stands (read this first; supersedes the sections below where they differ)

**Governing texts (stamped, read-only):**
- `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207{,_part2,_part3}.md`;
- `docs/preregistration/microbe_round3_amendment.md` (= arch-v2 deviations 04), `microbe_round3_route.md` and
  `docs/novelty_checks/microbe_round3_20261207.md`: stamp row `4df0147dcb8a`; rulings
  `docs/preregistration/microbe_round3_lead_rulings.md` (M1–M8);
- deviations 03: row `1add9b88f0af`;
- `docs/preregistration/microbe_round3_deviations_01.md` (option 2: pre-fit before the claim): STAMPED by the lead.
- Plan: `docs/plans/round3/M3_round3_plan.md`. Backlog for RESULTS.md: `docs/plans/round3/M3_results_backlog.md`.

**Rulings that bind now:**
- H3 England keeps the dev02 §0 rule plus the tightenings of amendment §4. Its route is first-in-class, scoped to
  the task; the Warren recipe (both genus versions) and the tuned GBM twins `xgb_v4clr_tuned` / `xgb_v4mr_tuned`
  are mandatory comparators.
- R3-A (SeqShare-X) is descriptive in every cell (A3, part-2 D1). Its code goes in `sentinel/models/microbe_r3/`,
  never in `sentinel/models/microbe/`, which the NEON guard hashes. Every R3-A entry point calls
  `microbe_r3.guard.require_round3_stamp`. `stamp.require_stamp` does not cover the round-3 files (log E47).
- Option 2 (deviations 01): every per-domain final model of the NEON look is fitted before the claim. The claim only
  loads pinned states, predicts, seals and scores, and refuses on any hash difference.
- **Disk:** M3 cap 20 GB until the NEON look is scored. Then keep only the Test-B states (§10.5), delete the rest, and
  write a deletion record. `df` before each part; stop below 65 GB free.
- **P3-1:** code review runs in parallel. Code-pin row first (`extra.pre_review` = true). Nothing final before the
  review passes and the lead stamps it.
- **25 shared files are 0444** (`docs/plans/round3/SHARED_CODE_FREEZE_M2.md`): never edit them; use new modules.

**Done in round 3 (log entries E45–E47 in `docs/preregistration/microbe_arch_v2_log.md`):**
- `xgb_clr_tuned` G fold 18 and its merge. GEO power file `microbe_geo_power.json` (`b5d321c1…`): all 8 GEO
  targets are underpowered on the 2024 holdout.
- D1 provenance script `scripts/adhoc/microbe_d1_gate_recompute.py`; the lead's row `20c413894154` reproduces the
  gate.
- SILVA 138.2 NR99 downloaded: `sentinel_data/raw/silva_138_2/`, md5 matches the publisher.
- Novelty: `docs/novelty_checks/microbe_round3_systematic_20261207.md` (5 APIs; H3 stays first-in-class).
- R3-A guard: `sentinel/models/microbe_r3/guard.py` (+ 12 tests).
- GEO extension: `sentinel/models/microbe/geo_look.py` (new) and its calls in `scripts/eval/microbe_final.py`.
- Option-2 pre-fit:
  - `sentinel/models/microbe/prefit.py`: fit/predict split, exact on synthetic data; gzip states; pinned loading;
    `verify_pinned` before the claim;
  - `scripts/eval/microbe_prefit.py`: 3 parts × 19 domains = 1,045 states, a fixed plan file, per-part manifests;
  - `scripts/eval/microbe_code_pin.py`: P3-1 rows `a238f976db0c` (no fit ran under it) and then `22a0c568f5a6`.
- Candidate writer `scripts/eval/microbe_freeze_candidate_v2.py`. Candidate `FREEZE_microbe_candidate.json`:
  M\* = `ens_ridge_v4clr+xgb_v4clr` on `lodo` (tie with `lodo_x001` → primary track, confirmed); M\*_GEO =
  `xgb_v4mr`. It must be regenerated after the pre-fit finishes, so that it pins the manifests.
- **NEON-path review commissioned:** it writes `docs/preregistration/reviews/microbe_neon_look_path_review_20261207.md`.

**Running (2026-12-08 04:04Z onward):**
- three pre-fit lanes without forests (`sentinel_runs/microbe/round3/prefit_lane.sh`, status
  `prefit_{P_timeout,P_reserve,G_timeout}.status`);
- the watcher `prefit_forest_after.sh`, which starts the forest lane `prefit_lane_rf.sh` of each part when its first
  lane prints "lane PART done". The forest lane checks `df` before each job and stops below 65 + 6 GB.
- One process per part only: one manifest each.
- When all three parts are done: regenerate the candidate (`microbe_freeze_candidate_v2.py`) and record the manifest
  hashes in the log. The event-track development run (protocol §10.7) is still owed; its comparators are ruled at the
  stamp.

**England components already written (package `sentinel/models/microbe_ea/`, outside the NEON hash):**
- `scoring.py`: Spearman, Δρ with the letter-group bootstrap, Holm, B4 seeds, group-centred R²; tests `tests/test_microbe_ea_scoring.py` (6).
- `design.py`: the England design from the stream outputs, NEON exact-window taxonomy, the out-of-vocabulary share for G-A1; tests `tests/test_microbe_ea_design.py` (5).

**Next, in order:**
1. **England driver** `scripts/eval/microbe_ea_final.py`. It follows the guard order in `testlook_ea.py`'s docstring
   and logs only under workstream `M3-microbe`, experiment `M3E/test`, splits `M3E/…` (dev03 §2.4). It needs these
   components first:
   - (a) an England design builder from `processed/ea_biofilm/{samples,tokens,sequences}.parquet`. Stream `seq_id` =
     sha1(window); the NEON V4 unit key = "v4:" + sha1(window)[:16]; the letter group is the first character of
     `sample_title`;
   - (b) England pre-fit states: NEON fits on **all** development rows with descriptors off, as a new pre-fit part;
   - (c) the Warren recipe: genus relative abundance, the authors' filter (< 0.001 % aggregate or < 10 samples),
     published hyperparameters for TON, and the authors' search for the other heads (amendment §4.4);
   - (d) classifier genus: an RDP-style naive Bayes, k = 8, on SILVA 138.2 trimmed to the window (§4.3);
   - (e) the tuned twins `xgb_v4clr_tuned` / `xgb_v4mr_tuned` (W6 grid on the same features);
   - (f) WA-PLS[V4] applied to England;
   - (g) scoring: Spearman per determinand, Δρ against every comparator, a 22-group cluster bootstrap with B = 2,000,
     Holm over the confirmatory determinands, intersection–union, each seed (B4).
   - **Defect to fix before the stream runs:** `scripts/data/download_ea_biofilm.py` stops at `free < 50` GB; the
     floor is 60 GB (I-11), and 65 GB is the M3 forest-phase stop.
2. **R3-A code** in `sentinel/models/microbe_r3/` (amendment §3).
   - Label-free gates G-A1/G-A2 come after the England stream; development gate DG-A on NEON.
   - Register a code-pin row before its first fit. Its review comes later.
3. The England guard's third review and the read stream (order of ruling M7), then the ids freeze, the label
   download, and the look.

## Earlier state (2026-11-10)


## Architecture round v2 — where it stands (read this first)

Governing files (all in `docs/preregistration/`, stamped, read-only, never edited): `microbe_arch_v2_amendment.md`,
`microbe_arch_v2_lead_rulings.md` (wins over the amendment), `microbe_arch_v2_deviations_01.md`,
`microbe_arch_v2_dev01_lead_rulings.md` (wins over deviations 01). The append-only execution log is
`microbe_arch_v2_log.md` (entries E1–E23 so far): every ruling received, every launch, every result and every row
id is there. Read its last entries before doing anything.

- **Released:** step 1 on `lodo` only; keys A0, XGB_V4CLR_MO, CALIBRATION, NICHE_S_QMP, GEO_POWER.
  **Not released (do not start):** D2 NicheGeo-Phys, the added EA family, H4, GAS-3, `niche_s_doy`, any EA label
  download, and any slot-#8 arm (`xgb_v4mr_stack` / D3b) before the lead's `microbe/d1_gate_evaluation` row.
- **Code:** `sentinel/models/microbe/{niche,archv2,stamp,v4mr,wa}.py`, runner
  `scripts/train/microbe_arch_v2_cv.py`, tests `tests/test_microbe_archv2.py` (79) and `tests/test_microbe_niche.py`.
  `niche.py`, `archv2.py` and the runner are hashed into every fold shard: none of the three may be edited
  between the first shard of a model and its merge.
- **Results so far (development LODO, mean pooled R², 3 seeds where stochastic; experiment
  `microbe_arch_v2_cv`):** `niche_s` (D1, slot #6) P 0.186, G 0.199; `xgb_nichez_context` (control) P 0.139,
  G 0.178; `tabpfn_v4clr` P 0.305. On P, D1 is well below the existing V4 tables (0.314–0.325): a negative result
  on its face. The D1 gate is evaluated once, by the lead, from registry rows; M3 states no gate outcome.
- **Held:** `xgb_v4mr` (slot #7). Train-only timing projects 41.6 CPU-h on `lodo` (21.2 per family) against the
  stamped 6 CPU-h budget (log E23). It waits for a lead ruling; no fallback is invented by M3.
- **Running (2026-11-11 01:35 UTC):** two CPU lanes, 6 threads each (lead capacity ruling: at most 12 threads in
  total across M3 CPU jobs), launcher `sentinel_runs/microbe/logs/archv2_cpu_lane.sh`, status files
  `logs/archv2_lane_{a,b}.status`:
  lane a = `niche_s_a0` fold shards + merge, then `xgb_v4clr_3000` P fold shards + merge;
  lane b = `wa_tol` + `wa_pls` (P, G), `rf_v4clr` P, `xgb_gfo` P, `xgb_v4clr_mo` P.
  GPU (lock helper, never GPU 2): `tabpfn_v4clr` G and `tabpfn_clr` G, logs `logs/archv2_tabpfn_*_G.log`.
- **Then (lead's order):** when every B6 prerequisite is finished on `lodo`, one message to the lead with the row
  ids per model and family and the words "gate prerequisites complete". After that: `niche_s_tax`, the family G
  comparators (`archv2_queue_a.jobs` lists them), the tuned tables on G (one-thread fold shards), `xgb_clr_stack`
  only if D3b runs, the G9 ensemble, the GEO power file (once), the G10 choice row, `niche_s_qmp` only if that
  row names G1.
- **Rules that are easy to break:** a counted model is never rerun; a fold shard is fitted once; the 2024 holdout
  is never scored; no EA label file is opened; `scripts/eval/microbe_final.py` is never run without the
  lead-written `FREEZE_microbe.json`; no git commit; processes are killed by PID only.

## Before the architecture round (existing track; the text below is the state of 2026-11-10 00:30 EST)

The W6 tuned tables (`rf_clr_tuned`, `xgb_clr_tuned`) on `lodo` have finished since; the queue described in the
earlier version of this file is gone.

## State (development CV only; holdout and reserve untouched; no FREEZE)
- **Protocol log:** `docs/preregistration/microbe_protocol.md`. Every cycle was declared before its results.
  - §10.2: phase 1, fusion control, cycle 2 (enlarged track `lodo_x001`, sha `a6141698…`).
  - §10.3: cycle 3 (V4 harmonisation).
  - §10.4: cycle 4 (+context).
  - §10.5: Test-B 2025 (secondary, pre-registered).
  - §10.6: cycle-4 outcome, cross-release transfer, cycle 5.
  - §10.7: event track.
- **Mean dev-LODO R² (8 targets):**

  | Model | Mean dev-LODO R² |
  |---|---|
  | Ens[V4-Ridge + V4-XGB] | 0.325 |
  | V4-XGB+context | 0.317 |
  | V4-XGB | **0.314** |
  | Ens[Ridge + XGB] (baseline fusion) | 0.307 |
  | TabPFN | 0.291 |
  | V4-Ridge | 0.291 |
  | XGB[genus-CLR] | 0.289 |
  | XGB+context | 0.286 |
  | Ridge[genus-CLR] | 0.284 |
  | SeqClust | 0.256 |
  | RF[genus-CLR] | 0.252 |
  | SeqSet-kmer | 0.239 |

- **Controls:**
  - Permutation null: RF[genus-CLR], 20 permutations, real > all nulls on 8/8 targets (p = 1/21). V4-XGB, 3
    permutations, real > all on 8/8 (null R² −0.07 to −0.32).
  - Site-identity probe on 1,215 events: site 96.2% (logistic regression) and 92.3% (RF); domain 98.3%.
- **Cross-release transfer 002→001:** fails for every model on TN, TP and DOC (TP R² ≈ −1), which points to an era
  level shift. SC transfers: V4-XGB 0.479 vs genus XGB 0.142.
- **Built and tested, not run:**
  - test scorer `scripts/eval/microbe_final.py`;
  - guard `sentinel/models/microbe/testlook.py`;
  - tests `tests/test_microbe_testlook.py` (7 tests): lead-written FREEZE only, candidate file refused; claim
    exclusive (O_EXCL) and tied to pid/host; refused if the registry holds a test row; access closes at sealing;
    sealed SHA256SUMS checked against the registry sealed row; unlisted files refused; rescore refused once scoring
    rows exist; BaseException aborts; event-track errors recorded as `event_track_not_run`; data pins and
    artifacts verified before the claim; code hash = full import closure (incl. events.py → ew_scoring, hazards,
    early_warning, metrics, bootstrap, package `__init__`s);
  - candidate writer `scripts/eval/microbe_freeze_candidate.py`;
  - event adapter `sentinel/events/microbe.py`, `scripts/eval/events_microbe.py`,
    `docs/preregistration/events_microbe_protocol.md` (smoke-tested only; no logged event result yet).
- **Data:**
  - `emp_freshwater` (EMP R1 Deblur-150, 4,723 samples / 7 studies, 0.19 GB raw); 82% of .002 read mass appears
    exactly in EMP V4.
  - `interim/microbe_seqemb/kmer5_v4.npy` (0.9 GB).
  - The upstream per-bottle chemistry key issue is a known issue (lead, 2026-11-09); the workaround stays.
- **Novelty:** `docs/novelty_checks/microbe.md`, updated 2026-11-10. The claim wording must name V4 harmonisation,
  not "frozen DNA-LM embedding".
- **Configurations tried (dev CV):**
  - 21 DNA-encoded / SENTINEL candidate configurations on LODO-family tracks, plus 2 on cross-release;
  - about 30 baseline configurations (incl. the parity baselines added in cycles 2–4);
  - all are in the registry.

## SOTA plan (docs/plans/sota_campaign.md; for lead review before new compute)

### 1. Diagnosis: where M3 stands on validation (dev LODO, paired site- and domain-cluster bootstrap, Holm over 8)

| Comparator | V4-XGB | V4-XGB+context |
|---|---|---|
| Tier-0 season + location (`tier0_best`) | Beats on TP, SC (turbidity and chl-a positive, but they fail Holm on the domain unit) | Beats on TP, DOC, SC, turbidity, chl-a |
| RF[genus-CLR] (the published-method family: Hermans 2024, Pilgrim 2022 use RF on taxa) | Beats on DOC (+0.14) and SC (+0.11) | Beats on DOC, SC |
| XGB[genus-CLR] (strongest untuned GBM) | Beats on DOC (+0.07) and SC (+0.06) | Ties on DOC (p 0.012 / 0.042) and SC |
| Ridge[genus-CLR], TabPFN, Ens[Ridge+XGB] | Ties on every target; per-target best baselines win on NO3, turbidity, SC (point estimates) | — |
| H-M3 dev analogue (beat tier-0, RF and XGB) | 1 target (SC); DOC misses tier-0 (p 0.054) | 0 targets |

W6 tuned RF/XGB results are pending.

**Why it is not SOTA yet:**
- **(a) Power.** There are 33 sites and 19 domains. The minimum detectable ΔR² is 0.10–0.20 on dev, and the
  2024 holdout (214 events) has less power.
- **(b) Strong tier-0 for some targets.** Season + location is strong for DOC, NO3 and DO in unseen domains.
- **(c) Composition tables hold the signal.** Rule 5 asks whether the learned model has information the GBM
  lacks; for whole-amplicon embeddings the answer was no. The informative lever was the *unit* (V4-harmonised
  exact sequences), which XGB already exploits.

The realistic label is **first-in-class** (no held-out-region prior art found), which needs the same bar.

### 2. Levers, ranked by expected gain per GPU-hour

| Rank | Lever | Comparator parity | Cost |
|---|---|---|---|
| L1 | **More labelled data with parity.** Rule 4: more data comes first. | Baselines get the same rows | CPU only |
| L2 | **Unseen-test power.** Test-B 2025 (pre-registered §10.5) and a pooled 2024+2025 analysis. | — | ~0 compute |
| L3 | **EMP V4 pretraining** (cycle 6). | Comparator: same model without pretraining, and the tables | ≤ 8 GPU-h in ≤ 2 h chunks |
| L4 | **DNA-LM embeddings of V4 windows** (DNABERT-S, then DNABERT-2 if licence and size allow), with SeqClust/SeqSet. | — | ~1 GPU-h embedding, then CPU |
| L5 | **Method:** cross-fitted stacking or multi-task tables. | — | CPU, cheap |

- **L1 detail:**
  - Done: `lodo_x001` (+517 .001 events). It gave +0.01 for tables and +0.01 for V4-Ridge.
  - Next: an external geography with paired chemistry, e.g. England EA river-biofilm 16S (694 sites; access and
    paired chemistry to be checked) or US EPA NRSA / USGS 16S if released with chemistry. These are new sources,
    so they are unseen test blocks too.
  - Expected gain: largest (power-limited task).
- **L2 detail:** raises test power by about 2× when NEON RELEASE-2027 lands (about Jan 2027).
- **L3 detail:**
  - Masked-abundance or contrastive set pretraining of the SeqSet on 4,723 EMP freshwater samples plus NEON dev
    communities, on V4[:150] tokens.
  - V4 harmonisation makes EMP usable (82% read-mass overlap).
  - Expected gain: uncertain. SeqSet is currently below the tables, and Rule 5 says pretraining is the right kind
    of lever when tables tie.
- **L4 detail:** the cycle-5 k-mer V4 SeqSet is declared. Expected gain: low to moderate. Whole-amplicon DNABERT was
  worse than k-mers and genus.
- **L5 detail:** expected gain small, with a forking-path risk. Only one pre-declared configuration.

### 3. Tracks and their unseen test blocks

| Track | Unseen test block |
|---|---|
| Primary `lodo` (or `lodo_x001`) × time-out | 2024 holdout, 214 events (unscored) |
| Cross-release reserve | .001 events before 2017, 190 events (unscored) |
| Test-B (secondary) | 2025 events, after RELEASE-2027 |
| External geography (proposed, L1) | A new source (e.g. England EA). Protocol section, frozen split sha256 and power check before any result. Train on NEON, test on the external source (and the reverse). Rule 2 justification: out-of-region transfer is the practical use case. |
| Event track | The same blocks, scored in the same single pass (frozen σ/Platt) |

### 4. Caps and ETA

| Item | Cap | ETA |
|---|---|---|
| Current track | ≤ 8 further configurations: cycle 5 (2), cycle 6 EMP (≤ 4), one stacking config, one L4 config | — |
| External track | ≤ 6 configurations | Access-dependent, 1–2 weeks |
| Freeze candidate on the current path (W6 tuning, logged comparisons, selection, event dev run, candidate file) | — | ~1.5 days |
| With cycles 5 and 6 first | — | ~4 days |

**Recommendation.** Do not spend the 2024 primary block yet. The current best candidate passes only one target
on the dev analogue, and the bar needs two. Run cycles 5 and 6 (capped) and then freeze, so that one block is
scored only with the best-supported model. Test-B and the external track add unseen power afterwards. If the lead
prefers to freeze now, the freeze path is ready: candidate V4-XGB (or the §6 selection at that time), track `lodo`.

## Next steps (in order)
1. After W6, run the logged comparisons once with the final references:
   `microbe_compare.py --schemes lodo lodo_x001 release_002_to_001 --refs tier0_best rf_clr rf_clr_tuned xgb_clr xgb_clr_tuned ridge_clr tabpfn_clr ens_ridge_clr+xgb_clr rf_clr_context xgb_clr_context --pass-refs …`
2. Run the logged event dev run for the candidate(s): `scripts/eval/events_microbe.py --model <M*> --scheme <track>`.
3. Run cycles 5 and 6 if the lead approves. Then apply the §6 selection over the full DNA-encoded candidate set,
   `microbe_freeze_candidate.py`, and send it to the lead. **Never** run `microbe_final.py` before the lead writes
   `FREEZE_microbe.json`.
