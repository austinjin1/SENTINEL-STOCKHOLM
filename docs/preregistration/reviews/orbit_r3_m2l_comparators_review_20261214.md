# SENTINEL-Orbit: review of the M2L comparator materialisation (O41 Q2, O43, O44)

- **Reviewer:** independent reviewer (AI-assisted).
- **Date:** 2026-12-14, 12:30 EST, from `date`.
- **Rules applied:**
  - O41 Q2 (`orbit_round3_lead_ruling_o41_m2l_design_20261214.md`, row `2c01525d0d2a`);
  - O43 (`…o43_d3_readings_20261214.md`);
  - O44 (`…o44_gbm_hist_refit_20261214.md`, `1055f9d7…`, row `0119a346c59a`), including the lead's acceptance of `force_row_wise=True`, relayed by M2.

## Under review

| File | sha256 | Tests |
|---|---|---|
| `scripts/adhoc/orbit/orbit_r3_m2l_comparators.py` | `2dd186941ffc522b0d02ea4f31060dafa03fa461922b186fc8003102dfab9cd9` | `tests/test_orbit_r3_m2l_comparators.py` `aa3fb67c…`: **62 passed** |
| `sentinel/models/orbit_v3/cmp_bundle_l.py` | `1d484327f3f8c6baa03a60a68ccdf5ec0270a3208a7e5cf813fbba47d1027596` | (same file) |

- **The script against `b00dd1e9`:** I diffed it against the copy of `b00dd1e9` in the writer's scratch (`m2l_cmp/mut/base`). The only change is the `O44_DISCLOSURE` string, which now names `num_threads 1, deterministic=True, force_row_wise=True` and the lead's acceptance.
- **How the tests ran:** in a scratch tree, under the audit hook that refuses writes outside the scratchpad (0 refused).
- **What I did not do:** write under `sentinel_runs/orbit/v3/comparators_L/` (it does not exist), write any registry row, refit, or read a raw AquaCorr or test-role value.
- **What I relied on:** the writer's `dry3` outputs, for the 43-minute finalize and the refits.

## Verdict: PASS

The lead's explicit check holds: the refits use exactly the original fit and early-stopping rows, read no test-role row, and never open the raw AquaCorr file. There is one Low test note (N-1).

1. **Exactly the original rows.**
   - **The code.** `orbitv3_comparators.py` fits a GBM on `AD.cells(tab)["fit"]` with early stopping on `["inner"]` (`s2_only` applies only to the `pooled_s2only` set, which no selected member uses). K2's `gbm_refitter` does the same.
   - **The materialisation** loads the table the same way (`D.load_dev(base)`, `DM.load`, `AD.load_v6a`, `AD.assemble`). It uses the same `cells`, and makes the same `fit_gbm_bag(X[fit], …, X[inner], y[inner], GBM_GRID[j], seeds=GBM_SELECTED_SEEDS)` call. For MDN_B it uses the same `mdn_matrix` → `fill_inputs` → `JointMDN` on `fit & rows_ok`.
   - **The effect**, from the dry3 record:
     - all six bags use 259,119 fit and 5,406 inner rows;
     - five bags reproduce K2's `bag_sha256` exactly, which is impossible with any other rows or stopping;
     - every bag's first three early-stopping rounds equal `member.json`'s, the O44 bag included;
     - each MDN fit's `n_fit` and fill medians equal `member.json`, both checked in code;
     - the six MDN fits reproduce the stored `preds.npz` within ≤ 1.8e-8 log10 on all their stored rows.
2. **No test-role row and no raw AquaCorr read.**
   - `refuse_test_rows` refuses any `role` or `tblock` value containing "test". `refuse_testl` refuses any Test-L id among AquaCorr rows or store acquisitions. `cmp_bundle_l.predict` takes the same `refuse_ids`.
   - Keys only, I confirmed that `dev_v5` (54,733 rows) and `dev_v5m` (55,381) hold only train/val roles and 0 protected rows. dev_v6a holds none either (my D3 review).
   - The writer's traced data reads are the dev_v5, dev_v5m and dev_v6a caches, the lake cache, the K2 files and the comparator member files. They include no `aquacorr_matchups.parquet` and no look folder.
   - My own trace of the load path did not finish inside the 8-minute limit (`load_table` is slow under nice 15). So that conclusion rests on the writer's trace and on my reading of the code paths, which open no other source.
3. **GBM parity.**
   - **The exact-K2 rule:** a bag's predictions over the whole table must have the same sha256 as K2's recorded `bag_sha256`. Otherwise the part stops (exit 3) and no booster is saved. `finalize` refuses unless all six match.
   - **The O44 rule** (chl-a `gbm_hist` only): a self-parity target `bd4d90b0…`, with the same call plus `n_threads=1, deterministic=True, force_row_wise=True`.
   - `finalize` also requires each bag to have been fitted under its own rule.
   - **dry3:** 0846152f, dfbc9c62, 13e772f9, a0fa58c0 and 58b9f2b7 equal K2's. The O44 bag is `bd4d90b0` (K2's was `f5e8bb80`). The saved model strings reproduce each bag exactly.
4. **The MDN tolerance.** `|Δ| ≤ 1e-4` log10 against the stored `preds.npz` on all stored rows, with the same NaN rows and at least one row compared. dry3: 0, 0, 0, 1.46e-8, 1.80e-8, 0, so no refit becomes the comparator. Row independence also holds: the K2 cell alone, 997 shuffled rows, reversed order and single rows all give the same predictions.
5. **The re-formed R-10.**
   - R-10 = `average_log10(mdn_b_hist, gbm_hist)`. For chl-a it uses the O44 bag.
   - `finalize` checks that the bundle's R-10 equals that average.
   - `o44_recheck` refuses an R-10 that is not the re-formed average, and a `gbm_hist` that is not the `bd4d90b0` bag.
6. **`plan_o44_rows`.**
   - It reads `k2.json` only at `089b76ea…`, the pinned sha (K2 script `dbfc0289`, matching pin row `7bd4ec1a8253`).
   - It carries K2's values 87.99216804599655 (`gbm_hist`) and 85.47566269835983 (`r10`) as `k2_value`. I checked both against `k2.json`.
   - The labelled K2 chl-a rows must number K2's `n` (14,632). The value is the natural MdSA on those rows, with the sha of the predictions on the labelled rows and on the cell.
7. **`o44_recheck` and the O42 exclusion.**
   - `load_o42_exclusions` reads `sentinel_runs/orbit/round3/o42_touched_rows_20261214.csv` only at `f8b6133b…`. That equals my O42 file byte for byte.
   - Exclusions are applied per target to that target's cell. K2's rule is then run per target on the remaining rows.
8. **Inputs at their recorded shas.**
   - `k2_units_verified`: Atlas `preds.npz` at `k2.json` `extra.atlas_preds_sha256`.
   - `k2_comparators_verified`:
     - GBM from the bundle, at its rule's expected sha;
     - MDN_B from K2's stored member files, at `extra.member_preds_sha256`, with the composite formed as K2 formed it;
     - R-10 re-formed.
9. **The disclosure text.** It is O44 item 5's sentence with the exact settings added, as the lead asked: "…replaced by a deterministic single-thread refit (num_threads 1, deterministic=True, force_row_wise=True; force_row_wise accepted by the lead as part of O44's setting) with identical inputs and early-stopping rounds, and K2 was re-checked against it." It is written into `parity.json` and the bundle.
10. **`cmp_bundle_l`.**
    - `load` and `predict` verify `SHA256SUMS` before reading anything else.
    - `predict` refuses `refuse_ids` before any prediction.
    - MDN prediction runs on fixed 2,048-row chunks, with the last chunk padded by repeating its last row. So a row's value does not depend on the table, which dry3's row-independence checks confirm.
    - The saved column mask is used, not one re-derived from a new table.
    - The `finalize` round trip reproduces every hash, and the bundle's `SHA256SUMS` is `38ff9a18…`.

## The writer's readings

| Reading | Assessment |
|---|---|
| `force_row_wise` pinned | **Correct.** The `bd4d90b0` sha was produced with it, so the target is only reproducible with it, and the lead has now accepted it and recorded it in the disclosure. |
| `o44_recheck` "passed" requires every K2 comparator beaten | **Correct.** O44 item 3 says "by the K2 rule", and K2's rule requires every comparator. The two named comparators are reported separately in `res["o44"]`. |
| Exclusions apply to AquaCorr rows only | **Correct.** The O42 list holds dev_v6a AquaCorr `matchup_id`s whose WQP-path labels V-1 or V-2 touched. dev_v5m rows carry no wqp_v2 label. |

## Notes

**N-1 (Low).** The tests need the real runs root. `test_manifest_carries_o44`, and others that use the K2 files, fail with an empty runs root (`selection_val/k2_selection.csv` not found). With the real root, read-only, under the audit hook, all 62 pass and nothing is written. Synthetic K2 fixtures would make the suite self-contained.

**N-2 (Information).** `plan_refit_rows`, `plan_o44_rows`, `k2_recheck` and `o44_recheck` are only defined here; this script never runs them. Their real runs (the O44 rows, the O44 re-check and the O42 re-exam) are separate steps. Their outputs go to the lead before the freeze (O44 item 3: if the re-check fails, Test-L does not run).

**N-3 (Information).** The `--write` run must reproduce dry3 bit for bit (`--expect-dry-run`; finalize compares every prediction sha). `SHA256SUMS` `38ff9a18…` is the expected bundle.
