# SENTINEL-Orbit: review of the R-16 power-run input builder

- **Reviewer:** independent reviewer (AI-assisted).
- **Date:** 2026-12-14, 05:49 EST, from `date`.
- **Rule applied:** lead ruling Q-A (a) of 2026-12-14, relayed by M2:
  - neither the pinned comparator file nor the power script changes;
  - turbidity's `ntu_class` is rebuilt from dev_v5m's `turbidity_unit_class` ∈ {NTU, unspecified} (O33), by row_id;
  - the input's sha goes into the power record.

## Under review

| File | sha256 |
|---|---|
| `scripts/adhoc/orbit/orbit_r3_power_input.py` | `5acf11b9a37d86d6870191b313daa380fae09d82fa85f8ed0081cc76409770a2` |
| `scripts/train/orbitv2_power.py` (consumer; confirmed unchanged at its registered sha) | `abb8a2b1…` |

### Inputs, confirmed on disk

- **Comparator SHA256SUMS:**
  - `sentinel_runs/orbit/v2/comparators/base/SHA256SUMS` is `11cd2682cf1f…`;
  - `val_rows.parquet` is `62117f4710a2…`, equal to the entry listed in that SHA256SUMS.
- **Prediction table:** `sentinel_runs/orbit/v2/power_input/val_preds_orbitv2_dev_v5m.parquet` is `0d64c73ad235…`, mode 0444. It is byte-identical to the conformal dry run's scratch file `m2s_conformal/val_preds_orbitv2_dev_v5m.parquet`.
- **Offsets:** the dry run's offsets JSON and the `--write` artefact `sentinel_runs/orbit/v2/conformal/conformal_orbitv2_dev_v5m.json` are both `36563d4af4f6…`.

**How I checked.**
- I read the full script and the consumer's use of the columns: `REQUIRED`, `ntu_class` for turbidity only, `arm:<name>`, and the duplicate key (target, cell, row_id).
- I ran M2's dry-run command once, without `--write`. It wrote nothing, and its record equals M2's.
- I ran an independent check (`atlas/power_input_check.py`). It calls `build()` on the same inputs and compares the output with the inputs by separate code.
- Only validation data was read: the comparator validation rows, the validation prediction table, and dev_v5m rows filtered to `role == "val"`.
- Nothing was written. No registry row was written, and no file other than my review files was edited.

## Verdict: PASS, with one disclosure for the power record (P-1)

**The lead's four checks:**

1. **The arm columns come exactly from the look-exact table.**
   - The script joins `arm:v1` / `arm:v2` with `merge(..., on=["target", "row_id"], how="left", validate="many_to_one")`, after refusing a repeated (target, row_id) in the table.
   - My separate dictionary lookup gives exactly the same values for every one of the 29,124 rows, NaN positions included.
   - All 20,323 base-target rows are finite, and no Track N row has an arm value (both refused otherwise).
   - Every (target, row_id) of the table is used: 0 rows of the table are left out of the input.
2. **The comparator rows are as frozen.**
   - The script checks the SHA256SUMS file's own sha and then `val_rows.parquet` against its listed entry before reading.
   - In the output, every column of `val_rows.parquet` other than `ntu_class` is exactly equal to the frozen file (`Series.equals`): ids, cells, blocks, y, small_lake, added, and all `cmp:` and `cmpd:` columns.
3. **`ntu_class` follows Q-A (a).**
   - Turbidity rows: `ntu_class` equals `turbidity_unit_class ∈ {NTU, unspecified}`, joined by row_id. Validation-role rows only are read, and the read is checked after it.
   - The unit classes are 2,313 NTU and 1 unspecified, so all 2,314 rows are NTU-class. The comparator rule had 2,313, so exactly 1 row changed.
   - A turbidity row without a unit class is refused, and no row_id repeats in the unit table.
   - Non-turbidity rows: `ntu_class` is identical to the frozen file. The column is bool with no NaN, so the `astype(bool)` does not alter it.
   - The expression `A & turb | (~turb & old)` parses as `(A & turb) | (~turb & old)`, which is correct.
4. **No row is dropped or duplicated.**
   - 29,124 rows in and out, in the same order.
   - 0 duplicates on (target, cell, row_id), the power script's key.
   - Cells: 22,036 `valxany_lake` and 7,088 `valxval_lake`. The many-to-one join serves a row that sits in both cells from the one table entry.

**P-1 (Low; disclosure for the power record). The prediction table was not made by the reviewed code.**
- The table was produced by the conformal dry run of 04:32 EST. Its sidecar records `orbitv2_conformal.py` `5b811bcb…` and `orbitv2_test_s.py` `8727eb33…`. Neither is a reviewed version; the reviewed versions are `4ea15c10…` / `5c392710…` / `d45b0e30…`.
- The `--write` run under the reviewed code, at 05:40, wrote the offsets and sidecar only. The prediction table is written by dry runs only.
- **Evidence that the values are what the reviewed code gives:**
  - the offsets of both runs are byte-identical for v1 and v2 at both levels and all four targets. They are fitted from the same mixtures' quantiles, which `arm_columns` / `predict_v1` also turn into the medians;
  - the table's v1 agrees with the frozen v1's stored validation predictions (`compare_satwq_v5_noaug_ssl3`) to max |Δ| 5.4e-8 log10 on all 15,481 common pairs;
  - both runs report the same v2 parity against the stored A0 networks (3.7e-7 on 16,071 rows).
- **What the power record must do:** state the producing code shas (conformal `5b811bcb`, look `8727eb33`, 04:32 dry run), the byte-identity of the offsets with the reviewed `--write` run, and the sha of the input table.
- **Optional alternative:** a dry run of the reviewed conformal script into scratch, confirming the table's sha equals `0d64c73a…`, would remove the caveat.

**I-1 (Information).**
- `--write` checks that the file does not exist and then replaces a temp file. This is not `O_EXCL`, which is harmless with one writer.
- The input sha is recorded in the sidecar, and the power script also hashes `--val-rows` into its record.
