# SENTINEL-Orbit round 3: review of the Atlas §2.3 selection and K2 script (O23; O24–O26)

**Reviewer:** independent reviewer (AI-assisted).
**Opened:** 2026-12-08, 16:51 EST. **Completed:** 2026-12-08, 17:11 EST. Both times are from `date`.

**Under review.** The verdict applies to exactly these bytes:

| File | sha256 |
|---|---|
| `scripts/adhoc/orbit/orbit_r3_atlas_selection.py` | `ccf1f95c9a0c6327d1cfa4e8139d608cc07f712dcef8ea06b20c08aef5d0b4ff` |
| `tests/test_orbit_r3_atlas_selection.py` (9 tests) | `2d19c656a26c540fdcba932953df30b14f06525e897f805a97d03db49b466713` |
| `scripts/adhoc/orbit/orbit_r3_atlas_selection_pin.py` | `11276cb2565141f085d1f7502891a4e07a2207f64b20461bcebd79d55f455366` |

**Governing texts.** Each one equals the sha its stamp row records.

| Text | sha256 | Stamp row |
|---|---|---|
| `orbit_round3_amendment.md` (§2.3, §3 items 2 and 6, §6.1, §6.5, §6.6) | `9d36c115…` | `50b4ded1e96d` |
| Lead rulings 05 (O23) | `ff3e824c…` | `16fcea711795` |
| Lead rulings 06 (O24–O26) | `3c5ba97b…` | `e6d6953279ed` |
| `orbit_arch_v2_amendment.md` §3.7 | `5001373d…` | `51a841e48437` |
| `orbit_arch_v2_lead_rulings.md` (R-10, R-14, R-17, R-18a) | `0a554541…` | `51a841e48437` |

**State at review.**
- No row of `orbit_round3/atlas_selection` or `orbit_round3/atlas_selection_pin` exists.
- **The R-18a reference.** It is `docs/preregistration/FREEZE_orbit.json`, sha `81ccfa2a…`, status FROZEN, built from candidate `3a7eab0b…`.

**What I did not read.**
- No validation value.
- No Atlas or comparator prediction file, and no `network.json`. I only listed the run directories.
- Nothing under `test_looks/`. M2's v1 look is running.

**How the tests ran.**
- In a scratch copy of the repo, with a scratch runs root and an empty data root.
- 4 threads, nice 15, one run at a time.

## Verdict: PASS WITH FIXES. Not ready to pin as it stands.

| Item | Result |
|---|---|
| 1. Stage kill | **PASS**. The units.py provenance is noted under R-2. |
| 2. Stage K2 | **PASS**. O24's "≤ 2023" cell and the per-sensor MDN_B composite are both the faithful readings. |
| 3. Ordering and data access | **PASS** on what was asked. R-3 closes a gap that remains. |
| 4. Tests under mutation | **FAIL as it stands.** All 7 cell-filter mutations are killed. 6 script-level mutations of the threshold, both-endpoints and strictness rules survive. |

**What the result means.**
- The computation matches the governing texts.
- Three fixes are required **before the pin**, because each one changes bytes the pin records (R-1 to R-3).
- A short diff re-check follows, then the pin.

## 1. Stage kill (§2.3, §3.7, R-18a)

| Requirement | What the script does | Verdict |
|---|---|---|
| The stamped functions are used unchanged | It imports `sentinel.models.orbit_v2.units` and calls `U.score`, `U.paired` and `U.kill_criterion` directly (l.152–155). Nothing is reimplemented. | ✓, with the provenance note below |
| `kill_stricter` | Not called. This is correct. R-18a's stricter-outcome step exists only for a first computation against a v1 *candidate*. The script computes once, against `FREEZE_orbit.json`, and refuses if `guard.load_freeze()` fails (l.444). | ✓ |
| The 9 main networks | `assemble_atlas` (l.95–135) checks the following: a DONE file; `network.json` variant `main`, unit, init and seed = 100 × unit + init (seeds 0–2, 100–102, 200–202, R-17); selectable and not smoke; equal targets, config hash, dev_v6a build and prediction rows; one key set; every network re-aligned by key; and the mixture shape. The reported model is `U.members`' equal-weight average of the 3 unit mixtures. | ✓. Mutations S15 (no re-alignment) and S16 (no seed check) are killed. |
| `valxval_lake` common rows | `U.score(..., cells=(SELECT_CELL,), other={'v1': …})` uses `PL.PRIMARY_CELL` of `dev_v5` (`DM.BASE_VERSION`). The rows are those where the label, Atlas and v1 are all finite. `U.paired` runs on exactly those rows. | ✓ (I-2) |
| Carried only if v1 − Atlas ≥ 2.0 on **both** chl-a and Secchi | `kill_criterion(atlas, v1)`: gain = v1 − Atlas, `>= KILL_MARGIN_POINTS` (2.0) for every target in `KILL_TARGETS` = (chla, secchi). This is §3.7 exactly. | ✓ |
| v1 from `val_row_preds` of row `903323f1393c`; the reference is FREEZE `81ccfa2a` | The script reads `compare_satwq_v5_noaug_ssl3/val_row_preds.parquet`, column `SENTINEL`, exactly as the stamped `orbitv2_units.v1_predictions` does. | ✓ (L-1) |

**Why the v1 predictions are the frozen model's.**
- Row `903323f1393c`'s recorded argv is `orbit_compare.py --version dev_v5 --satwq satwq_v5_noaug_ssl3_s0 … _s4 --label satwq_v5_noaug_ssl3`.
- Those are exactly the 5 `satwq_checkpoints` of FREEZE `81ccfa2a`.
- The 5 `model.pt` files are 0444 and are dated before that run. Their sha256 match the FREEZE's `weights_sha256` today.
- The FREEZE has `blend_with: null`.
- So these predictions are the frozen v1 seed ensemble on dev_v5 `valxval_lake`.
- The script records the FREEZE sha and the parquet sha, but checks neither (L-1).

**Provenance note on `units.py`.** This is part of R-2.
- The file on disk is `bd1c9ba332b7…`.
- The arch-v2 stamp row `51a841e48437` (lead, 2026-11-10 23:59:11Z) maps it to `032ca5325b59…`.
- The file was last modified at 20:31 EST that evening, 92 minutes after the stamp. It was first committed at `bd1c9ba3` in `0dfd3d2` (2026-11-12, "stamps, lead rulings…"). M2's handoff lists `bd1c9ba3` as "unchanged and already reported".
- `scripts/train/orbitv2_units.py` and `tests/test_orbit_v2_units.py` also differ from their stamp-map shas.
- No copy of `032ca532` exists in git or among the 194 copies on disk, so byte identity of the four functions with the stamped file cannot be shown.
- **As they stand,** they implement §3.7, R-17 and R-18a as written:
  - the margin is 2.0 and inclusive;
  - both targets must pass;
  - each unit must be strictly lower.
- The stamped tests kill every units-level mutation (U1–U6, §4).
- I found no lead record that names `bd1c9ba3`.

## 2. Stage K2 (§6.6; O24–O26)

### The cell (O24)

**What the script filters on (l.177–181):** AquaCorr rows (`kind != "dev"`), sensor L5/L7/L8/L9, role `val`, date ≤ 2023-12-31, in-lake, not buffer-excluded.

**"≤ 2023" versus the older `sel_landsat` rule.** O24's literal reading is the right one.
- §6.5 defines the cell as "val-role × Landsat × ≤ 2023".
- The test block it gates, Test-L (§6.1), takes every year up to 2023-12-31.
- `atlas_data.cells()["sel_landsat"]` (val tblock, 2022–2023) would not be the validation analogue of Test-L.
- `sel_landsat` is used nowhere else in the code (grep). In particular, Atlas does not use it to train or to stop: early stopping uses the dev_v5m inner rows only.
- Mutations S2 and S2b (the tblock rule, and 2022–2023 only) are killed.

**In-lake and not buffer-excluded.**
- O24 and §6.5 do not name these two filters.
- They are §6.1's lock rules, and K2 gates a Test-L that has both. Mirroring them is faithful.

**Coverage.** Every row of the cell can be predicted.
- Atlas predicts every row outside its fit cell (`orbitv3_atlas.py` l.123).
- Every comparator member predicts every non-fit row (`orbitv3_comparators.py` l.85), and an MDN member wherever its inputs exist.
- Val-role rows are never fit or inner rows.

**Data.** dev_v6a excludes test-role rows, rows dated ≥ 2024 and Test-L rows by construction (§4.2).

### The per-sensor MDN_B members as a composite (M2's reading)

**Is it a faithful member?** Yes.
- Under the stamped rule, a member must predict every labelled row of the cell (`val_mdsa`). On the mixed Landsat cell, neither per-sensor member can be scored alone.
- Without the composite, §3 item 2's "per sensor" part of the family would silently drop out of the Landsat selection.
- Routing each row to its own sensor's model is how per-sensor MDNs are applied in the published practice.
- Both halves use one configuration (iterations, input scale, head and read-out). So it is one member, selected per target on the whole cell, as O24 requires.
- Selecting the L8/9 and L5/7 configurations separately on their own sub-cells would not be a member under the stamped selection.

**Is it comparator-favouring?** Yes, mildly, in the direction O24 accepts.
- It adds 24 candidates to the MDN_B family. Selection over more candidates can only lower the selected comparator's validation MdSA.
- The selection runs on the cell K2 judges.
- O24 itself states that this favours the comparator.
- It is conservative for Atlas.

**Other families.**
- The S2 per-sensor member is left out; it cannot predict Landsat rows.
- The descriptive `pooled_s2only` GBM set is left out.
- The 5 families are exactly §3 item 2's: MDN_B ACOLITE (per-sensor composite and pooled), MDN_B + history, GBM pooled, GBM + view A, GBM + history.
- Mutation S22 (sensors swapped) is killed.

### Selection, GBM bags, R-10 and the K2 rule

**Selection (O24).** Per target, the stamped `CMP.select_member` runs over `CMP.val_mdsa` on the cell, in stamped member order (l.235–251). ✓ S23 is killed.

**GBM 9-seed bags (R-14).**
- A selected GBM member is refitted with `CMP.fit_gbm_bag(..., seeds=GBM_SELECTED_SEEDS = range(9))`.
- The refit uses the same feature frame, fit rows (`np.where(fit, y, nan)[fit]`) and inner early-stopping rows as `orbitv3_comparators.py` (l.363–379).
- That bag is the comparator. One bag is shared when a family and R-10 select the same member. ✓ S21 is killed.

**R-10 (§3 item 2, "expanded families").**
- The script takes `CMP.average_log10` of two members:
  - the MDN_B member selected over both MDN_B families;
  - the GBM member selected over the three GBM families, as its 9-seed bag.
- ✓ S20 is killed.

**The K2 rule (O26).**
- On each endpoint, the script computes the natural row-weighted MdSA on the labelled rows of the cell where every unit and every comparator is finite.
- `U.units_all_better(3 unit scores, comparator)` is applied for each comparator (the 5 families and R-10) and each endpoint.
- K2 passes only if every one holds (l.254–271). Strictness comes from the stamped `x < comparator`.
- ✓ S8b, S9 and S10b are killed. S8 and S10 survive (§4).

## 3. Ordering and data access

**Refusal before any read.**
- How it was checked: `main` was run for both stages under an audit hook, against a scratch registry. The registry was first empty, then held a pin row of a different sha.
- Result: all 4 runs refuse with "O23: sha256 ccf1f95c9a0c… of this script is not registered".
- The only non-code file opened is the registry. `require_pin` (l.434) runs before any import that loads data.

**No test or protected rows.**
- The script reads through these loaders only:
  - `D.load_dev` (`guard.check_rows` refuses protected rows);
  - `DM.load` (the dev_v5m guards);
  - `AD.load_v6a` (refuses any protected row, and dev_v6a excludes them by construction).
- `guard.load_freeze()` is read-only.
- There is no `testlook`, `allow_test` or test-look path.

**Pin writer.**
- It refuses if the review file is missing, or if any `orbit_round3/atlas_selection` row exists.
- It records the script, test, review and rulings shas.
- R-3 shows why its "no run before the pin" check is not yet sufficient.

## 4. Tests under mutation

- **Baseline:** 9/9 new tests and 20/20 stamped `test_orbit_v2_units.py` tests pass.
- **Script mutations** were run against the new tests. **Units-level mutations** (`orbit_v2/units.py`) were run against both test files.

| Rule | Mutation | New tests | Stamped units tests |
|---|---|---|---|
| **Cell filter** | S1 no date; S2 tblock rule; S2b 2022–2023; S3 `<` 2023-12-31; S4 no in-lake; S5 no buffer; S6 no role; S7 no kind | **all killed** | n/a |
| **Threshold ≥ 2.0** | S13 script rule at 1.0; S13b at 3.0; S13c `> 2.0` | **survive** | n/a |
| | U1 margin 1.0; U2 `>` margin | survive | killed |
| **Both endpoints** | S12 kill decided on chl-a only | **survives** | n/a |
| | S8 K2: last target decides | **survives** | n/a |
| | S8b K2: either target; S9 K2 chl-a only | killed | n/a |
| | U3 kill on any target | survives | killed |
| | U6 `KILL_TARGETS` chl-a only | killed | killed |
| **Strictness** | S10 K2 `≤` | **survives** | n/a |
| | S10b any unit | killed | n/a |
| | U4 `units_all_better` `≤` | survives | killed |
| | U5 any unit | killed | killed |
| **Other** | S11 kill arguments swapped; S14 other cell; S15; S16; S19 no pin; S20; S21; S22; S23 | killed | n/a |
| | S17 smoke network allowed; S18 wrong v1 column | survive | n/a |

**What the table shows.**
- The threshold, both-endpoints and strictness rules are tested where they live, in `units.py`, by the stamped tests.
- The new tests have no boundary or split cases. A script that bypassed or misapplied those functions would pass them: S12, S13, S13b, S13c, S8 and S10.

## Required before the pin

Each of these changes the script or test bytes that the pin records.

**R-1. Tests that fail under the six survivors.** Add to `tests/test_orbit_r3_atlas_selection.py`:
- **(a)** A kill case where Atlas gains ≥ 2 on chl-a but not on Secchi must not carry Atlas, and the reverse case too (kills S12). For example, v1 is noisy on chl-a only.
- **(b)** Kill gains of exactly 2.0, 1.99 and 2.5 must give pass, fail and pass. For example, monkeypatch `U.paired` to return fixed `mdsa_a` and `mdsa_b`. This kills S13, S13b and S13c.
- **(c)** A K2 case where chl-a fails and Secchi passes must not pass (kills S8).
- **(d)** A K2 tie, where a comparator's MdSA equals a unit's, must not pass. For example, use a comparator identical to one unit (kills S10).
- **Optional:** a smoke or non-selectable network is refused (S17); `v1_predictions` reads column `SENTINEL` (S18).

**R-2. Pin the code the rule runs on, not only the script.**
- **The problem.**
  - The pin binds `ccf1f95c…`. The stamped rule lives in other files: `units.py`, `orbit_v2/train.py`, `orbit_v2/comparators.py`, `orbit_v3/comparators.py`, `orbit_v3/atlas_data.py`, `orbit/evaluate.py`, `orbit/pipeline.py` and the loaders.
  - These are under active development; `orbit_v2/train.py` changed today, between code pins `0633a2764357` and `a16492685007`.
  - A change to any of them after the pin would change the kill or K2 outcome, and the pin check would still pass.
- **The fix.**
  - The pin row maps the script's static import closure to sha256. Use the round-3 code-pin tool: `codepin.files_for((SCRIPT,))` / `pin_map`.
  - The script verifies that map against disk right after `require_pin`, before any read, as `CP.require_code_pin` does for fits.
- **This also settles the provenance note.** The pin then names `units.py` = `bd1c9ba3…`, so the lead can confirm that version as the one in force rather than the stamp map's `032ca532…`.

**R-3. Record every real run.**
- **The gap.**
  - A run without `--register` prints the kill or K2 numbers and leaves no registry row.
  - The pin writer refuses only if `orbit_round3/atlas_selection` rows exist.
  - So after an unregistered run, a modified script could be pinned and run again, and the record would not show that numbers had been seen.
- **The fix.** Either:
  - write one control row under `orbit_round3/atlas_selection` right after `require_pin` and before any read (for example `run_started`, carrying the stage and the sha); or
  - make registration unconditional on a real run.
- **The consequence.** After that, a re-pin needs a lead note.

## Low and Info

**L-1. Check the v1 reference rather than only recording it.** Assert all three:
- `freeze["satwq_checkpoints"]` are the 5 networks of `903323f1393c`'s argv;
- `blend_with` is null;
- the parquet sha equals a value fixed now.

**L-2. Make O26's estimand exact.** O26 fixes "all labelled rows of the cell".
- In practice the common rows equal those rows: selected members predict every labelled row, and the units and GBM bags predict every row.
- The script reports `n` and `n_labelled` but does not refuse a shortfall. It should.

**L-3. Record what was scored.**
- Record the sha256 of each network's and each used member's `preds.npz`.
- Store, or hash, the 9-seed bag predictions that K2 scores.

**I-1.** `U.score` is called with `levels=("arm", "unit")`, where `evaluate_arms` uses `("arm",)`.
- The rows are identical, because the arm mixture is the concatenation of the unit mixtures, so a unit's non-finite output is the arm's too.
- This only adds the descriptive unit MdSAs.

**I-2.** If no member of a family predicts every labelled row of the cell, `select_member` raises and K2 stops.
- The stamped rule has no fallback, so that case is the lead's decision.
- The fix must not be an edit made after seeing which members failed.

**I-3.** The kill stage reports Atlas's chl-a selection score.
- It does not apply §3.6, which needs A0.
- The tie order A0, c3, c2, c1, SceneRef, Atlas is for that later step.

## Evidence

All of it is in the reviewer's scratchpad: `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/atlas/`.

| What | Files |
|---|---|
| Snapshot of the reviewed files | `snap/` |
| Baseline run | `baseline.log` |
| Mutation harness | `mutate_atlas.py` |
| Mutation results | `mutation_results.txt` (script), `mutation_results_units.txt` (units) |
| Ordering audit | `ordering_check.py`, run under `../ps/o19_audit_run.py` |
