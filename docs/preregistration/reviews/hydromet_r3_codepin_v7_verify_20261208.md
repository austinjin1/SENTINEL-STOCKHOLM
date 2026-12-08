# Verification: M6 SENTINEL-Hydro code-pin v7 (the G1c-Ta interaction fix, option A)

**Date:** 2026-12-08, 16:03–16:25 EST.
**Reviewer:** the same independent reviewer as the v2, v3 and v6 reviews. The check was read-only, CPU only, and run at nice 15 with 4 threads, one run at a time. Nothing was fitted or registered.

**Entry:** `docs/preregistration/hydromet_round3_code_pins_v7.json`
- sha256 `384503b2195b57a3f4c79ab117c0457d79eed18a3d283f384dfd68e2f0c95263`;
- row `ac9431fafc3a` (`pre_review` true; it supersedes v6 `52df55ada722`);
- 163 files, every pinned hash matching the disk at 16:10.

**New files under check:**

| File | sha256 |
|---|---|
| `sentinel/hydromet_sota/r3/gbm_c_ta.py` | `b287cc2dfcaa366e…` |
| `scripts/train/hydromet_r3_loro_gbm_ta.py` | `b200be4427d70666…` |
| `tests/test_hydromet_r3_gbm_c_ta.py` | `3965d267e320e1f9…` |

**The ruling.** Option A: in G1c-Ta's hour interaction, srad is rebuilt as `f_solar_cloud_ratio × f_solar_clearsky_wm2`.

## Verdict: **PASS**

## (a) The rebuilt column equals srad where the clip does not bind, and no excluded feature enters

**The identity holds by the frozen code.**
- `gso_mt/solar.py` sets `rso = max((0.75 + 2e-5·z)·Ra, 1)` (the clear-sky channel) and `cloud = clip(srad / rso, 0, 1.2)`.
- So `cloud × rso` equals `srad` whenever `0 ≤ srad ≤ 1.2·rso`, and equals `1.2·rso` where the clip binds. This holds whatever the 1 W m⁻² floor on rso does.
- The solar channels are computed from the same site-cell `srad_wm2` forcing (`gso_mt/data.py:505-506`). `f_srad_wm2_m1` is that forcing's lag-0 trailing one-day mean (`models/hydromet/features.py:105-110`; `trailing(w=1)` returns the value itself).

**Measured on the test fixture** (`synth_v2(8, 3, 6, 3, seed=1)`, 116,880 rows, all srad finite):
- where the clip does not bind, `max |cloud×rso − srad|` is 3.05e-5 W m⁻², i.e. float32 rounding;
- the clip binds on 804 rows, where the column is `1.2·rso`.

**What enters the interaction.**
- In the frozen code, `f_srad_wm2_m1` enters only through `INTERACT` (`gbm_ref.py:44`), and `INTERACT` is used only by `InstGBM` (`:249, 254, 293`) and by `extra_names` (`:86`). `extra_names` is used only by round-2 code, not on the r3 path.
- `InstGBMTa` (`r3/gbm_c_ta.py:38-77`) overrides every method that reads the frozen column pick: `__init__`, `design` and `mean_over`.
- The inherited `fit`, `refit`, `_xyw` and `at` reach the columns only through `design` and `mean_over`.
- Its block is the frozen `hour_block(hour, x3, kind)` (`gbm_ref.py:89-95`, 17 columns): 4 harmonics of the sample's hour, their products with `[f_tmax_c_m1, f_tmin_c_m1, f_solar_cloud_ratio × f_solar_clearsky_wm2]`, and the row-kind flag.
- All four features are in G1c-Ta's D24 list. The hour and the kind flag are row attributes of the frozen recipe, the same for every variant.
- The base columns are `restrict_ta`'s set: 17 dynamic features plus statics and calendar, with no srad, precipitation, PET, P−PET, API, snow, wind, humidity or VPD.

**Result: no feature outside D24 enters**, the block included.

## (b) The wrapper changes nothing else in the frozen recipe

`scripts/train/hydromet_r3_loro_gbm_ta.py` does only these things:
1. It verifies the entry, which must pin itself, the module and the runner (`:48`).
2. It writes `inst_interaction.json` into each fold directory (`:59-68`). This is a record only.
3. It sets the runner's `sys.argv` to `--variant g1c_ta`, its seed, budget, folds, optional `--entry` and `--smoke` (`:69-71`).
4. It runs the pinned, unchanged runner `scripts/train/hydromet_r3_loro_gbm.py` (`8dd2dd99…`, the same as v6) via `runner.main()` inside `gbm_c_ta.installed()` (`:74-75`).

**Everything the runner owns still applies.** The runner's own pin check, its thread count (4), the member cache, the budget exit (75), the K4 ledger and the candidate files are all the runner's.

**The class swap.**
- `installed()` swaps `gbm_ref.InstGBM` for one process only. It refuses to stack and restores the frozen class even on error; both are tested.
- `GBMRef.fit` builds `InstGBM` only through the module-global name (`gbm_ref.py:408`).
- No other module binds the name at import: `tests/test_hydromet_sota_v2_gbm.py` uses `G.InstGBM` by attribute.
- The direct-form candidates and every daily member are untouched.

**Nothing from the failed v6 runs leaks.** The six G1c-Ta `cache/` and `cand/` directories were empty, because the v6 runs failed at the first `InstGBM` construction, before anything was cached.

## (c) Every v6 file is unchanged

**On disk.** All 148 v6 files still match their v6 hashes.

**In the entry.** v6 → v7 changes **0** files and removes **0**. It adds 15:
- the module, the wrapper and the test;
- `gso_mt/synthetic.py`, which the test imports;
- the records: deviations 04–06 and the v6 re-check;
- `hydromet_r3_code_pins_v7.py`;
- `hydromet_r3_qhat_provenance_check.py` and `hydromet_r3_rows_counted.py`;
- four CPU-queue launchers.

**The closure.** An AST walk of all 39 pinned scripts and tests, following imports at every level, reaches 118 files, every one of them pinned.

## (d) The tests fail if the interaction falls back to `f_srad_wm2_m1`

**As written:** `tests/test_hydromet_r3_gbm_c_ta.py` gives **5 passed** (with `test_hydromet_r3_gbm_c.py`, 8 passed).

**Two fallback mutants**, applied in-process:

| Mutant | What it does | Failing tests |
|---|---|---|
| `x3` returns the forcing srad | Simulates an interaction that falls back to `f_srad_wm2_m1` | **3 FAIL**: the rebuilt-srad test (on the 804 clipped rows), the production-path fit on G1c-Ta inputs, and the `mean_over` test |
| `installed()` never swaps | The frozen `InstGBM` stays in place | **2 FAIL**: the production-path test (the frozen class cannot be built without `f_srad_wm2_m1`), and the install / restore test |

On G1c-Ta's own inputs a silent fallback is impossible, because `f_srad_wm2_m1` is not among the columns.

## Notes (none blocking)

- **G1c-Ta under v7 is already running.** A fold-R1 job (PID 1285734, started about 16:03) runs under v7: its `inst_interaction.json` cites `384503b2…`, row `ac9431fafc3a`, and the module and wrapper hashes above.
- **Missing record.** The module and wrapper docstrings cite "deviations entry 07", which does not exist yet. The change is recorded only in v7's `supersede_reason`. The lead's option-A ruling should be recorded there.
- **The rebuilt column is not srad everywhere.** It equals `1.2·clear-sky` where srad exceeds that (0.7 % of rows in the synthetic fixture). This is inherent in option A: both factors are stamped G1c-Ta inputs and srad itself is excluded.
- **Not reviewed here.** The added `hydromet_r3_qhat_provenance_check.py` (deviations 06, D31: C1 reported 6/6 folds, row `01ab280d2773`), `hydromet_r3_rows_counted.py` and the CPU launchers are outside this task. They change no pinned v6 file.
