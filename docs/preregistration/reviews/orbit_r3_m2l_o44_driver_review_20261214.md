# SENTINEL-Orbit: review of the O44 driver and the m2l_o44 pin set

- **Reviewer:** independent reviewer (AI-assisted).
- **Date:** 2026-12-14, 19:43 EST, from `date`.
- **Rules applied:**
  - O44 (`…o44_gbm_hist_refit_20261214.md`, row `0119a346c59a`), items 2–4;
  - O45 (`…o45_bundle_acceptance_20261214.md`, row `3ad07af16478`);
  - O42 item 3;
  - the lead's sequence: review, pin `--set m2l_o44`, lead stamp, then one `--register` run.

## Under review

| File | sha256 | Note |
|---|---|---|
| `scripts/adhoc/orbit/orbit_r3_m2l_o44.py` | `95564f1ade16858ce4602c430582705d007236bacb9e2bfae003859eab5b0bc4` | Replaces `c0b560cf`; the only change is `PIN_ENTRIES` = (driver, comparator script) in `--register`'s code-pin check |
| `tests/test_orbit_r3_m2l_o44.py` | `b75bce08ef16f7f413bc00414f2b950019ba5361da1de4643f49edc912f7247c` | **19 passed** under the audit hook (real roots read-only, 0 writes refused) |
| `scripts/adhoc/orbit/orbit_r3_code_pin.py` | `6400a44ddd8e6a7ec99a2f843a97a8e551af7a5761bccb4b85ae61cd2da9c4d3` | Replaces `703fe98e`; the lead's added item |

**How I checked.**
- **Reading:** the full driver and the pinned functions it calls (`orbit_r3_m2l_comparators.py` `2dd18694`, reviewed in `orbit_r3_m2l_comparators_review_20261214.md`; K2's `k2_rule`).
- **Mutations:** 9 of my own, under the audit hook (real roots), recording every refused write.
- **Pin writer:** the `--dry-run` of all four sets.
- **What I did not do:** run `--plan` or `--register`, write a pin or registry row, or read any Test-L value.

## Verdict: PASS

The driver may be pinned (`--set m2l_o44`), stamped and run once with `--register`. Two Low test notes, and one recommendation for the lead's stamp gate.

1. **No computation of its own.**
   - Every value and rule comes from the pinned script, loaded by path at `2dd18694` (refused otherwise): `load_k2_selection`, `load_selection_module`, `load_testl_ids`, `load_k2_json`, `load_table`, `guard_table`, `BL.predict(refuse_ids=Test-L)`, `k2_comparators_verified`, `k2_units_verified`, `plan_o44_rows`, `o44_recheck` and `load_o42_exclusions`.
   - The driver itself only checks the O45 bundle: SHA256SUMS `8a817e6b…`, `verify_sha256sums`, `val_preds.npz` `f3949367…`, and parity passed in mode "write".
   - It then assembles the record.
2. **Inputs match K2 and O44.**
   - `y` = `tab.y_log` by target, and `cell` = K2's own `SEL.landsat_cell(tab.df)`.
   - The comparators come from `k2_comparators_verified`: the bundle GBM at its rule's sha, which for chl-a `gbm_hist` is the O44 bag `bd4d90b0`; K2's stored MDN_B at its recorded sha; R-10 re-formed.
   - `plan_o44_rows` gets exactly the chl-a `gbm_hist` and `r10` of that set. `o44_recheck` re-checks both against `bd4d90b0` and the re-formed average.
   - `kind` and `key` come from `tab.df` for the O42 exclusion; the O42 file is read at `f8b6133b…`.
3. **"passed", and what the record carries.**
   - `passed` = `rc.passed and rx.passed` is right as a single gate: both outcomes stop Test-L. O44 item 3: "Test-L does not run". O42 item 3: "M2 stops and the lead rules".
   - The two outcomes differ in what follows, and the record keeps them apart: `o44_recheck` and `o42_reexam` each carry their own `passed`.
   - Per target, `k2_rule` gives `n`, `n_labelled`, every unit's MdSA, every comparator's MdSA and `units_beat`.
   - `o44.gbm_hist_beaten` / `r10_beaten`, `refit_replaced`, `excluded` (cell and scored rows) and `n_exclusions_listed` are all there, along with the two O44 rows with K2's values (87.99216804599655, 85.47566269835983), the bundle check, the guard counts and the disclosure.
   - That is enough for the lead.
4. **Write paths.**
   - `--plan` writes only `o44.json` under `--out`. It refuses an `--out` under `RUNS_ROOT` or the repo, and writes no registry row.
   - `--register` writes only the fixed `RECORD` (0444) and the two rows. Before that it requires:
     - the code pin of `PIN_ENTRIES`;
     - the round-3 stamp, inside `compute`;
     - no `--out`;
     - no existing record;
     - no existing `m2l_o44_k2cell_mdsa` row.
   - Mutants of each of those refusals were killed.
   - The record is written before the rows. If logging failed midway, the record would exist and a re-run would refuse, which is visible and safe. A failed run then needs the lead's hand.
5. **Test isolation (the I-1 lesson).**
   - An autouse fixture redirects `paths.RUNS_ROOT`, the driver's `RECORD` and the registry (both `log_result` and `read_registry`) to tmp.
   - Under all 9 of my mutants, run with the real roots under the write-blocking audit hook, **no write outside the scratchpad was attempted** (0 blocked).
   - The real registry gained rows during the run, but from other workstreams' own processes (M1-sonde, M5-bioassess, the lead's O45 row), not from these tests.

## Notes

**N-1 (Low; tests). A weak match string.** `test_plan_refuses_runs_root_and_repo` matches on the word "scratch". Under my mutant that removes the scratch guard (O3), `main` went on and failed elsewhere, with a message containing a path under my `…/scratchpad/…` tmp, so the test still passed. In an ordinary tmp the mutant would be caught, and isolation held either way. **Fix:** match the guard's own phrase, e.g. `"writes only to scratch"`.

**N-2 (Low; tests). The cell is not checked.** `test_compute_wiring` does not assert that the cell handed to `plan_o44_rows` and `o44_recheck` is `SEL.landsat_cell`'s: mutant O9 (all rows as the cell) survived. **Fix:** compare the passed cell with the fake `landsat_cell`.

**R-1 (recommendation; for the lead's sequence). The stamp is not enforced in code.**
- `--register` requires M2's pre-review code pin (`require_code_pin`) and the general round-3 stamp, but not the lead's stamp of the `m2l_o44` pin.
- The lead's order (review → pin → lead stamp → register) is therefore procedural. A `REQUIRED_ROWS`-style check would enforce it (the lead's stamp row naming the pin row and this driver's sha).

## The added item: `orbit_r3_code_pin.py` `703fe98e` → `6400a44d`

- **The diff**, against my `703fe98e` copy: exactly one entry is added to `SETS`, `"m2l_o44": ("scripts/adhoc/orbit/orbit_r3_m2l_o44.py", "scripts/adhoc/orbit/orbit_r3_m2l_comparators.py")`. The preceding `m2l_comparators` line gained only the trailing comma and lost the closing brace. Nothing else changed.
- **`--dry-run` of each set** (under the audit hook, no registry row), compared with the existing pin rows:

| Set | Files (dry run / pin row) | Pin row | Same file set | sha changes |
|---|---|---|---|---|
| `round3` | 76 / 76 | `d48a0d370d66` (latest) | yes | 0 |
| `d3` | 49 / 49 | `eb2d16bb5a1f` | yes | 0 |
| `m2l_comparators` | 59 / 59 | `592a91580e16` | yes | 0 |
| `m2l_o44` (new) | 60 | — | `m2l_comparators`'s 59 + the driver | — |

`PIN_ENTRIES` is right: the comparator script is loaded by path, so the driver's own static closure would not reach `cmp_bundle_l`, the K2 selection module and their imports. The new set covers them.

## Mutations (9, mine)

| Result | Mutants |
|---|---|
| **Killed (7)** | O1 (`passed` from `rc` only), O2 (exclusion dropped), O4 (record-exists check off), O5 (`--out` refusal off), O6 (row-exists check off), O7 (code pin off), O8 (`refuse_ids` dropped) |
| **Survived (2)** | O3 (N-1), O9 (N-2) |

Every mutant run left 0 writes outside the scratchpad.
