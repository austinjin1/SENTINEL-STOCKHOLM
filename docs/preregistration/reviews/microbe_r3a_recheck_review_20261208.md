# Independent re-check: M3 R3-A fixes under code pin `1d912b75f92b`, before DG-A

**Date:** 2026-12-08, about 02:53–03:50 EST.
**Reviewer:** the independent agent that wrote the R3-A code review
(`docs/preregistration/reviews/microbe_r3a_code_review_20261208.md`, FAIL). This is the re-check that lead ruling D4-4
requires before DG-A.
**Mode:** static re-check, read-only.
- No file was edited except this one. No registry row was written.
- Neither DG-A nor the gates script was run.
- Probes used synthetic designs, or label-free real windows and ids. No target value was read.
- pytest ran one run at a time, under `nice 15` with 4 threads. Mutations were applied in memory only.

**Code under re-check.** Code pin row **`1d912b75f92b`** (experiment `microbe_round3/code_pin_r3a`, `pre_review` =
true, 43 files).
- It supersedes `742af654ad9f`, the code reviewed earlier, and `0aa0cc1c74a8`, an intermediate pin that was never
  sent.
- All 43 files hash to the pin at 02:53 and at 03:47 EST. No file changed during the re-check.
- `1d912b75f92b` is the latest R3-A code-pin row.
- No `microbe_round3/r3a_dga` row, no gate row and no DG-A output exists.

**Lead texts.** All hash to their stamps:
- deviations 04 and its rulings: row `31f52418ff46`;
- deviations 03: `ab77d61a2861`;
- amendment and route: `4df0147dcb8a`;
- budget ruling: `ca148356aa77`.

## Verdict: **PASS**

**All sixteen findings (F1–F16) and the England fix E9 are fixed as M3 describes. I verified each in the code, and
each has a test that fails on pin `742af654ad9f`.**
- **F1.** My own probe of the original defect now gives **0 of 54** wrong outputs, against 18 of 54 on the old code.
  The new regression test fails on the old code (11 of 54 in my run).
- **F2.** The hash mask equals the full Bernoulli(0.30) draw exactly.
- **F3, F4, F7, F9.** The refusals and the charging do what the findings asked.
- **F5, F6.** Every mutation that survived my first review is now caught.
- **Nothing else changed.** In particular, `features.py` and `baselines.py` are untouched.

**One procedural item first (R1).** The DG-A driver refuses this file's name, because its name rule needs "review"
in the name and `microbe_r3a_recheck_20261208.md` has none. DG-A therefore cannot start with this file as
`--review`. That failure is safe. A byte-identical copy named, for example, `microbe_r3a_recheck_review_20261208.md`
is accepted by the driver; I checked this with the real function. The driver ties the review by its sha256, so the
copy is the same review. The lead decides.

Seven residual items (R1–R7) and four notes follow. None changes a DG-A number. R2–R6 are LOW fixes that can wait for
the next pin.

---

## 1. Every finding is fixed, each with a test that fails on `742af654ad9f`

**How I checked.**
- Git HEAD (`c0606d7`, 00:57 EST) holds all 31 files of pin `742af654ad9f` byte for byte. I re-hashed every one
  against that pin row.
- I built a scratch tree from `git archive HEAD`, copied in the nine **final** pinned test files, and pointed
  `PYTHONPATH` and `SENTINEL_RUNS` at scratch. The tree's `REPO_ROOT`, registry and logs were therefore scratch
  paths, so nothing real could be written.
- **Old code: 34 failed, 31 passed.** Every test M3 added for a finding is among the 34.
- **New code (the repository): 65 of 65 pass.**
- M3's fails-before log (07:03Z) predates both new pins, and one test file changed afterwards. I therefore re-ran the
  final tests myself. The domains and training-hash test also fails on the old code.

Most of the 34 failures are API errors: a missing function or argument. **Four fail on behaviour:**

| Test | Old code |
|---|---|
| F1 `test_f1_back_to_back_units_equal_a_cold_recomputation` | "11 of 54 outputs differ" (M3's run: 8 of 54; address reuse varies) |
| E9 `test_e9_unassigned_counts_as_a_category_in_the_window_majority` | the minority genus wins |
| F7 `test_f7_the_gates_refuse_without_a_matching_code_pin` | the old script reaches the budget check, so it would compute |
| F7 `test_f7_the_gates_have_no_print_only_mode` | `--log` is accepted, and the script reaches the budget check |

For the API-only tests, whether they protect the rule is shown by mutation (§6).

| Finding | Fix (new code) | Verified | Tests failing on `742af654ad9f` |
|---|---|---|---|
| F1 caches | `dga.use_design` and `clear_feature_caches` (`dga.py:56-76`); every fit and prediction goes through them (`:118`, `:132`); part (b) builds no reassigned design (`:183`) | §2 | `test_f1_back_to_back…` (behaviour), `test_f1_part_b…` |
| F2 sizing | hash VD mask (`residual.py:134-176`); a unit is a prepared step plus seed steps (`dga.py:155-218`; driver `:281-342`); cost re-measured (row `f1c380bec5eb`) | §3 | `test_f2_the_vd_mask…`, `test_f2_a_resumed_unit…` |
| F3 review check | exact heading line, name rule, current pin id (driver `:82-93`, called at `:241`) | §4 | 6 `test_f3_*` cases |
| F4 charging | `budget.Charge` and the ledger (`budget.py:83-162`); every R3-A script runs inside it | §5 | both `test_f4_*` |
| F5 statistics | `aggregate_a` and `aggregate_b`, with exact pair and seed keys (`dga.py:250-265`) | §6 | 3 `test_f5_*` |
| F6 leak and pairing paths | tests | §6 | `test_f6_…` |
| F7 gates | pin check, no print-only mode, one logged computation, EA-3 refusal (`microbe_r3_gates.py:82-146`); docstring (`microbe_ea/design.py:91-94`) | §7 | 3 `test_f7_*` |
| F8 reporting | anchor-only, R3-A minus anchor and `share_units_s0` in gate (a) (`dga.py:268-281`) | asserted in `test_f5_gate_a_pools…` | same |
| F9 provenance | tie per manifest and unit; write-once 0444; one score row; part-(b) training rows (driver `:111-205`, `:243-250`) | §8 | 6 `test_f9_*` |
| F10 pin | tests, simulator, split file and deviations 04 pinned | pin row (43 files) | pin content |
| F11 job cap | `--max-hours` in (0, 1.9] (driver `:223-224`) | read | `test_f11_…` |
| F12 VD reading | declared in deviations 04 §2 (stamped, D4-1) | §3 | `test_f12_…` |
| F13 target set | fixed target set; non-finite refuses (`dga.py:222-247`) | read | `test_f13_…` |
| F14 ledger field | `line` field fixed (`budget.py:162`) | read | `test_the_r3a_line_alone…` |
| F15 prep write-once | versioned, flock, O_EXCL, 0444, registered (`microbe_r3_prep.py:52-181`) | §10 | both `test_f15_*` |
| F16 ledger lines | score row carries the DG-A ledger lines (driver `:148-158`) | read | `test_f16_…` |
| E9 (England) | "unassigned" counted in the window vote (`microbe_ea/design.py:35-56`) | §9 | `test_e9_…` (behaviour) |

## 2. F1: the feature caches (items 1 and 9 of the brief)

- **`use_design`** (`dga.py:67-76`) clears the caches when the design object changes, or when `_V4_CACHE` holds a
  key that is not the current design's. It keeps a strong reference to the current design.
- **Every fit and prediction goes through it:**
  - the inner cross-fit;
  - the outer anchor;
  - the anchor predictions;
  - V4-XGB-nn.
- **`clear_feature_caches`** (`:56-64`) clears `baselines._V4_CACHE` and `_SE_CACHE`, `features._GC_CACHE` (the
  address-and-length genus-count cache), `niche._UT_CACHE` and v4mr's four caches.
- **Coverage.**
  - DG-A fits only `ridge_v4clr` and `xgb_v4clr`, through `prefit._fit_b`. That path reaches two id-keyed caches,
    `_V4_CACHE` and `_GC_CACHE`, and both are cleared.
  - The only id-keyed cache in the NEON modules that is not cleared is `niche._FOLD_CACHE`, which DG-A cannot reach
    (N3).
- **`features.py` and `baselines.py` are untouched.** Their sha256 (`22200785…`, `8279d7d0…`) equal pin
  `742af654ad9f`, and `git diff HEAD` is empty for every pinned NEON module.
- **My probe, re-run.** The real `run_unit`, 18 synthetic units back to back: **0 of 54** outputs differ from a
  cold-cache recomputation. On the old code the same probe gave 18 of 54.

## 3. F2: the hash mask and the size of DG-A (item 2)

- **The mask** (`residual.py:134-176`).
  - `vd_keep(seed, epoch, rows, clusters)` is a pure element-wise splitmix64 function of (seed, epoch, bag row,
    cluster).
  - Training passes `(seed, epoch)`. The s criterion passes `(seed, EVAL_EPOCH = 10⁶)`, which never collides with a
    training epoch.
- **It equals the full draw exactly.** On synthetic inputs over the real ranges (66,681 clusters, 1,215 rows):
  - mask over the present clusters against the full-matrix mask, sliced: **0 of 80 comparisons differ**, with and
    without permuting the rows;
  - `_pool` against an independent full-mask reference: **bitwise equal in 20 of 20 batches**.
- **It is Bernoulli(0.30).**
  - The removal rate is 0.29994 over 2.19 × 10⁸ cells.
  - The correlations between epochs, between seeds, between the criterion draw and epoch 0, between adjacent rows
    and between adjacent clusters are all at noise level, about 1e-4.
  - The per-row removed share has sd 0.0274, against a binomial 0.0265.
  - This draw replaces the pseudo-random stream of `742af654ad9f`, as deviations 04 §2 declares; no number exists
    under either.
- **Cost.**
  - The label-free cost row `f1c380bec5eb` (this pin; random targets; `microbe_r3_cost.py`, which overwrites every
    target with noise before computing) measures 2.5 CPU-s per epoch for the full fit. My measurement of the old code
    was 4.6.
  - DG-A projects to **11.3 job-hours at 21 epochs and 36.2 at 200**.
  - Ruling D4-3 keeps 200 epochs, with a stop for the lead above 30 after the first job (R7).

## 4. F3: the review refusal (item 3)

- **The check** (driver `:82-93`, called at `:241` with the current pin row) requires three things:
  - a line that is exactly the PASS heading;
  - a file named `microbe_r3a_*review*.md` in the reviews folder;
  - the current code-pin row id in the text.
- **Probed with the real function:**

| Review file | Result |
|---|---|
| my original review (FAIL) | refused: no exact PASS heading |
| PASS WITH FIXES; NOT PASS; FAIL lines containing "passes" | refused (5 tested cases) |
| a PASS file named `microbe_r3a_recheck_20261208.md` | **refused by the name rule (R1)** |
| the same bytes named `microbe_r3a_recheck_review_20261208.md` | accepted |
| a FAIL review that also carries the exact PASS heading as a separate line | **accepted (R2)** |
| a PASS heading with the pin id only inside a disclaimer | accepted: substring (R2) |

## 5. F4: charging on failure and kill (item 4)

- **`Charge`** (`budget.py:83-120`):
  - writes an fsync'd start row before any work;
  - turns SIGTERM and SIGHUP into `SystemExit`;
  - writes the end row in `__exit__`.
- **The ledger** (`:123-162`):
  - charges an ended job at its user + sys;
  - charges a start row with no end row at wall × threads / 6, capped at the job's timeout. That also covers the
    current job when headroom is checked mid-job;
  - counts legacy `TrainingRun` rows only when they are not marked `ledger_job`.
- **Shown:**
  - The live ledger already charges a failed job: `r3a_cost`, `failed: AttributeError`, 0.056 job-hours. The R3-A
    line is at 0.18 job-hours.
  - A SIGTERM probe (scratch ledger, a child burning CPU, `kill -TERM`): the end row is written with status
    `failed: SystemExit` and the real CPU time, and it is charged.
  - The kill stays at ≥ 35 job-hours or ≥ 2 GPU-h, on the R3-A line only. The comparator line only reports.

## 6. Mutation testing (item 5)

Each mutation was exec'd into the loaded module, or into a driver script as the tests load it, from a scratch pytest
plugin. No repository file was written. Each mutation ran against every test file that could catch it. The F1
back-to-back test was left out for mutations it cannot see, because it compares against recomputations made with
the same mutated code.

**Totals: 63 mutations; 44 caught, 19 survived. Every F5 and F6 mutation of my first review is now caught.**

| Rule | Mutation | Now | First review |
|---|---|---|---|
| Held-out domain in the inner cross-fit, or in the outer anchor | train ∪ test | caught | caught |
| Held-out labels as g_θ targets | fit_g on train ∪ test | **caught** (F6 test) | survived |
| Held-out labels in the s selection | select_s on train ∪ test | **caught** (F6) | survived |
| Training bags keep the removed clusters | removal skipped | **caught** (F6) | survived |
| V4-XGB-nn against the unreduced vocabulary | `reassign_tokens(design)` | **caught** (F1 test) | survived |
| Seed pairing, nn and anchor | seed 0 for all | **caught** (F1 test) | survived |
| Removal touches test tokens; removal rate 0.10 | — | caught | caught |
| Gate (a): per-domain; seed 0 only; median; maximum | 4 mutations | **caught** (F5 tests) | survived |
| Gate (a) threshold 0.0 or 0.20; gate (b) −0.5 or 0.0 | 4 mutations | **caught** (F5) | survived |
| Gate (b) R² → Spearman | — | **caught** (F5) | survived |
| A target silently dropped | nanmean | caught (F13) | — |
| use_design does not clear; predictions bypass use_design | 2 mutations | caught (F1 test) | — |
| `_GC_CACHE` dropped from the clear list | — | survived | — |
| Part (b) builds nn; a resumed unit refits | 2 mutations | caught | — |
| VD rate → 0; s grid without 0; ties to the larger s | 3 mutations | **caught** | VD rate: survived |
| VD hashed on batch positions; same VD mask every epoch | 2 mutations | survived | — |
| Inner folds 3; no standardisation; s criterion without VD; early-stopping fraction 0.50 | 4 mutations | survived | survived |
| Budget: cap 36; `>`; /4; comparators on the R3-A line; GPU cap 3 | 5 mutations | caught | caught |
| F4: no end row on failure; open job free; open job uncapped | 3 mutations | caught | — |
| F4: SIGTERM ignored; legacy rows double-counted | 2 mutations | survived | — |
| F14 `line` | — | caught | — |
| E9: drop "unassigned" before the vote | — | caught | — |
| G-A1 → 0; G-A2 → 0; "more than 3" → "more than 2" | 3 mutations | survived | survived |
| Driver helpers: loose heading; unbound pin; uncapped hours; unchecked tie; part-(b) rows; overwriting write | 6 mutations | caught | — |
| Gates `main` without the pin check | — | caught | — |
| DG-A `main` without the review, stamp, score-once or tie call | 4 mutations | survived | — |
| Gates `main` without the loss or once call; `load_prep` without the registration check | 3 mutations | survived | — |

**The survivors, judged.**
- **`_GC_CACHE` dropped.** My 18-unit probe with this mutation also finds **0 of 54** wrong. Under the new call
  order, `predict_state` allocates its output frame between the clear and the new V4 table, so the freed address is
  taken first. The `_GC_CACHE` clear is therefore a correct defensive layer, not a live defect. A deterministic test
  that the clear empties every cache would protect it (R4).
- **VD positions and VD epoch.** The F2 test's batch is bag rows 0–9, where positions equal rows, and no test checks
  that `fit_g` passes the epoch. The code is right on both (read; §3) (R4).
- **The residual constants and the G-A thresholds.** These are the same untested constants as in my first review.
  They were not part of F5 or F6, and the code holds the stamped values (R4).
- **SIGTERM.** My subprocess probe verifies it (§5) (R4).
- **`main` wiring.** The calls are present in the code (read): DG-A `:236-250`, gates `:110-116`, `load_prep`
  `:117-127` (R4).

## 7. F7: the G-A1/G-A2 driver (item 6)

- **Pin check.** The script refuses unless the latest `code_pin_r3a` row matches the current files.
- **One logged computation.** There is no print-only mode and no metric is written before the rows. It refuses once
  a gate row exists.
- **EA-3.** It refuses without the EA-3 loss row (`microbe_round3/ea_stream_qc`, `ea_150bp_loss_median`), and refuses
  when that row is flagged above 5 % (R5).
- **Charging.** The job runs inside `Charge`.
- **Docstring.** The `unit_overlap` docstring now says 230 bp and descriptive, with G-A1 at 150 bp.

## 8. F9: provenance and one score row (item 7)

- **The tie.** The manifest and every unit carry the code-pin row, the prep record's sha256, the review's sha256 and
  the stamps of deviations 03 and 04. A resume or score under another tie refuses.
- **Write-once outputs.** Every prediction and preparation file is written once (O_EXCL, 0444), and the score
  re-hashes them.
- **One score row.** A second score row per part is refused.
- **Part (b) anchors.** They must match DG-A's outer training rows by order hash and count. Their state hashes are
  recorded per unit and re-checked on resume, but not at score time (R3).

## 9. The new code paths (item 8)

- **`prefit_look` is gone from R3-A.**
  - `dga.lodo_domains` reads the stamped split file.
  - `dga.ids_order_hash` reproduces `prefit.fit_state`'s `train_ids_sha256`.
  - No R3-A module or script imports `prefit_look`; only a cross-check test does.
  - On real ids: `lodo_domains()` equals `prefit_look.domains()` (19 domains). All **25 of 25** pre-fit M\* states
    present (D01–D07) match DG-A's outer training rows by order hash and count, as part (b) requires.
- **E9** (ruling EA-2). "Unassigned" is a category in the read-weighted window vote, so a mostly-unassigned window
  stays unassigned. Exact ties are broken differently from `niche._majority` (N2).

## 10. Nothing else changed (item 9)

- **Pin to pin.** Between `742af654ad9f` and `1d912b75f92b`, these files changed:
  - `microbe_r3/budget.py`, `dga.py` and `residual.py`;
  - the four R3-A scripts;
  - `microbe_ea/design.py` (E9 and the F7 docstring).

  New in the pin:
  - `microbe_r3_cost.py`;
  - deviations 04;
  - the split file;
  - nine test files.

  Every other pinned file has the same sha256. I read every change, and each belongs to a finding, N1–N3 of
  deviations 04, E9 or the cost measurement.
- **Unpinned dependencies.** Since HEAD, none of `sentinel/core/*` and `microbe/testlook.py` has changed. NEON's
  `prefit_look.py` changed, but R3-A no longer imports it.
- **The intermediate pin.** `0aa0cc1c74a8` differs from the final pin only in the driver, `dga.py`, the cost and pin
  scripts, one test file and the split file.
- **Prep v2** (row `5da4d464a01e`, record `d900cbf5…`) was written under `0aa0cc1c74a8`. Its prep code equals the
  final pin's. Its three outputs are byte-identical to v1 (`39052464…`, `da25d32b…`, `9ae6fbb9…`) and 0444, and its
  record is registered.
- **Disk.** The part-(a) preparation pickles come to about 4.9 MB a unit (measured from the pre-fit's own states), so
  DG-A stays under §3.8's 0.5 GB.

---

## Residual items (none changes a DG-A number)

### R1 — PROCEDURAL — The driver refuses this file's name

**Where.** `scripts/train/microbe_r3_dga.py:85-86`.

**What happens.** The rule `microbe_r3a_[A-Za-z0-9_]*review[A-Za-z0-9_]*\.md` does not match the requested name. DG-A
cannot start with this file.

**Fix (the lead decides).** Authorise a byte-identical copy under a matching name; the sha256 tie is unchanged.
Changing the driver instead would need a new pin and a new re-check.

### R2 — LOW — Any standalone PASS line counts, and the pin is a substring

**Where.** `microbe_r3_dga.py:89-92`.

**What happens.** A FAIL review that also carries the PASS heading as a line of its own is accepted. The pin id may
sit anywhere in the text.

**Fix.** Require exactly one `## Verdict` line, and require it to be the PASS heading. Require the pin in a fixed form.

### R3 — LOW — Part (b)'s pre-fit states are not re-checked at score time

**Where.** `collect`, `microbe_r3_dga.py:128-145`; the launcher `r3a_dga_slot.sh:49-51`.

**What happens.**
- The score does not compare part (b)'s recorded state hashes with the current `prefit_manifest_P_timeout.json`.
- The launcher runs part (b) domain by domain as states appear, while D4-4 says part (b) waits for all 19 domains.
- If the pre-fit were superseded midway (deviations 01 §4), a score could mix two sets of states.

**Fix.** Either verify each unit's `outer_prefit_sha256` in `collect`, or hold part (b) until all 19 domains' states
exist.

### R4 — LOW — Test gaps

**What is untested** (all were verified by reading or by probe; §6):
- the guard calls in the drivers' `main` (DG-A `:236-250`, gates `:110-116`, `load_prep` `:117-127`);
- SIGTERM conversion;
- the legacy de-duplication;
- the VD row and epoch arguments;
- a deterministic `clear_feature_caches` check;
- the residual constants;
- the G-A1/G-A2 thresholds and the far boundary.

**Fix.**
- Run `main` with one failing guard per test.
- Add a subprocess SIGTERM test.
- Add `_pool` with non-trivial bag rows.
- Spy on the `fit_g` epochs.
- Assert that every cache is emptied on a design switch.
- Add boundary fixtures for G-A1/G-A2.

### R5 — LOW — The gates script trusts the loss row's flag

**Where.** `microbe_r3_gates.py:93`.

**What happens.** It reads `flag_over_5pct` instead of comparing the median loss itself.

**Fix.** Also refuse when `value > 0.05`.

### R6 — LOW — A crash between write and manifest save blocks the unit

**Where.** `microbe_r3_dga.py:316-320` and `:335-338`.

**What happens.** A SIGTERM between `write_once` and `_save` leaves a 0444 file the manifest does not list. Every
retry then raises `FileExistsError`. This fails closed, but needs manual clean-up.

**Fix.** Adopt an existing file whose sha256 equals the recomputed bytes.

### R7 — INFO — The D4-3 checkpoint and D4-4 load guard live outside the pin

**Where.**
- `sentinel_runs/microbe/round3/r3a_dga_slot.sh` (outside the repository);
- `scripts/eval/microbe_r3_reproject.py` (unpinned).

**What happens.** Both read correctly:
- jobs start below load 60, and are SIGTERMed and charged above 80;
- after the first completed job the projection runs, and it exits 3 above 30 job-hours, which stops the slot;
- the projection errs high.

**Fix.** Record their sha256 in the DG-A config, or pin them.

### Notes

- **N1 — The upper projection passes the kill.** At 200 epochs DG-A projects to 36.2 job-hours, above the 35 kill.
  D4-3 accepts this and checks after the first job.
- **N2 — E9's tie-break.** It differs from `niche._majority` at exact ties (`"__unassigned__"` sorts after
  capitalised genera; `""` sorts first). This affects 0 genus, 1 family and 0 order windows out of 73,353 NEON
  development windows.
- **N3 — `niche._FOLD_CACHE`.** It is id-keyed and not cleared, but unreachable from R3-A. Deviations 04 §2's "every
  id-keyed cache" holds for DG-A's paths.
- **N4 — Prep v2's pin.** Prep v2 names the intermediate pin `0aa0cc1c74a8`. Its prep code and outputs are identical
  (§10).

## What I ran

- **Hashes.** The 43 pinned files, twice; the 31 old-pin files from git HEAD.
- **Tests.** The R3-A tests and the E9 test on the new code: 65 of 65 pass. The final tests on the old code: 34 fail,
  31 pass.
- **F1 probe.** My probe, unchanged, on the new code, and again with the `_GC_CACHE` mutation.
- **F2 checks.** The hash mask: equality, reference and statistics.
- **F3 probes.** `require_review` on probe files in a scratch folder.
- **F4 probe.** SIGTERM inside `Charge`, with a scratch ledger.
- **New code paths.** The domains and order hash on real ids, against the pre-fit manifest.
- **E9.** The tie count on the NEON development windows (taxonomy only).
- **Mutations.** 63, in memory.
