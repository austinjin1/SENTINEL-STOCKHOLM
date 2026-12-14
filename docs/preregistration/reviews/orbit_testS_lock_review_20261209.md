# SENTINEL-Orbit: review of the Test-S id-list lock code (lead rulings 07, O30)

**Reviewer:** independent reviewer (AI-assisted).
**Opened:** 2026-12-09, 01:19 EST. **Completed:** 2026-12-09, 01:36 EST. Both times are from `date`.

**Under review.** The verdict applies to exactly these bytes:

| File | sha256 |
|---|---|
| `scripts/data/orbitv2_testS_lock.py` (1,093 lines) | `ea120c26543b8f83edf6a1960b6d9627452b1448e9b87c953c7292a962333e30` |
| `tests/test_orbitv2_testS_lock.py` (31 tests) | `e15b4c3aeeee8cb6b50b30fe028006039a022783d571b6ce525fec52b3580f10` |

**State.** No run on real data. No `orbit_testS_ids_*` or `orbit_testS_lock_*` file exists, and the registry has no `orbit_round3/testS_lock` row.

**How I checked.**
- I read the code in full.
- I diffed it against the pre-GLORIA version `db8658bb…`.
- I ran the tests in a scratch copy of the repo with an empty data root.
- I ran 15 mutations against the tests.
- I read no data file.

## Verdict: PASS

- Every item of the brief holds.
- **Tests:**
  - all 31 lock tests pass;
  - all 29 `tests/test_orbit_v2_looks.py` tests pass, including the closure test, with the lock script present;
  - all 15 mutations are killed.
- Three Low wording items, L-1 to L-3, need no code change before the lock runs.

## The brief, item by item

| Item | Finding |
|---|---|
| **Keys only** | Every table goes through `read_keys`. It needs an explicit column list and refuses any column outside `KEY_COLUMNS` or matching `label_like` (exact names, suffixes such as `_value`, `_outlier`, `_unit`, `_pred`, and prefixes such as `pred`, `cmp:`, `q|`). `build` re-checks every column read. **Per-target information:** AquaCorr `chla`/`sdd`/`tss`/`turbidity_n_same_day` (counts) and the WQP `target` name (used only as `w_<target>` flags and per-target counts). **One documented exception**, added on the lead's instruction: `gloria_label_presence`. For the train-role candidate ids only, it reads GLORIA's four target columns into arrow, reduces them at once to one boolean per sample, and keeps no value. See I-1. |
| **Row ids** | `sha1("<source>|<row_src_id>|<chip_id>")[:16]`. `row_src_id` is `str(matchup_id)` for AquaCorr and `<point_key>|YYYY-MM-DD` for WQP. This is identical to `data.build_table` (l.341) and `data.aquacorr_rows` / `data.wqp_rows`. Row-id collisions are refused. |
| **Merge = `data.dedupe`** | The order matches `build_table`: chip rows → `image_qc` → step 1 of `dedupe`, run on all roles and years. Step 1 merges AquaCorr rows only, within 20 m, same date and platform; the representative is the one with most centre water pixels, ties to the lowest `row_src_id`. `data.aquacorr_rows` drops no unlabelled row before `dedupe`, so the key-only rows are the same rows. `check_merge` runs `data.dedupe` itself and refuses any difference. Step 2 (WQP preference) needs labels, so it is flagged and counted (`wqp_preference_possible`), never excluded, as stated in `NOT_APPLIED`. |
| **Cell bounds** | `orbit_v2.looks.test_s_cell`: role `test`, not `buffer_excluded`, date from `2015-06-23` to `2023-12-31` inclusive (`>=` / `<=` on the normalised date), with `in_lake` choosing between the lake cell and the non-lake companion. The lock also applies the same window first. |
| **C-1** | Uses `m7keys.match` with the pinned M7 list (`4786aa12…`, 110 rows). The strict reading tests **every** member of an AquaCorr merged row (its own coordinates, water body, chip sensing date and site) and **every** site id of a WQP point-date's JRC-water samples. Rules (i), (ii) and both are counted, and so is the representative-only count. |
| **O2, dev_v5m** | The reference is the fit cell plus the inner cell of the pinned dev_v5m table under scheme `base` (`fit_and_inner`), taken after refusing protected rows and checking the split columns against the frozen rule. The test is within 100 m (chord distance, KD-tree per day) on the same in-situ date, from any member's point. |
| **O2, GLORIA** | `gloria_reference` reproduces `data.gloria_rows`' selection from keys: not `any_qc_flag`, finite coordinates, role `train`, not buffer-excluded, not an inner block, year ≤ 2021, time known. The lake lookup is read-only. "Labelled" means at least one of Chla, TSS, Turbidity or Secchi_depth is non-null and non-NaN. That is a superset of `gloria_rows`, which first applies the valid ranges, so it is the stricter guard. The test is within 100 m on the same UTC sample date. It is counted separately, and the GLORIA file is pinned by its own sha (`42f5e82c…`). |
| **Pins before any table** | `main` runs `preconditions` (registry only), then `verify_pins`, before `build`. `verify_pins` covers: the 7 stamped texts; FREEZE `81ccfa2a…` and its content pins of every folder read (AquaCorr tables, both chip stores, all three WQP matchup sets, the lake cache, HydroLAKES and its manifest); the dev_v5m table (which must also match its `info.json`); GLORIA; the M7 list; and `split.verify_split_file`. `--pins-only` reads no table. |
| **`--register`** | It is refused outside `docs/preregistration`, and refused when a lock row already exists. Every run, with or without the flag, refuses when an output exists, when the M2S candidate or FREEZE exists, or when the registry holds an M2S look row. |
| **Outputs** | Each output is written once, with `O_CREAT | O_EXCL` and mode 0444. A failure removes any files already written. The id-file sha256 is re-checked on disk. |

## Hash cross-check of the pinned texts

All seven texts match disk. Six of them match a lead stamp row; the split file is pinned by the v1 FREEZE instead.

| File | Pin | Stamp row with the same sha |
|---|---|---|
| `orbit_protocol.md` | `70225c35…` | `51a841e48437` |
| `orbit_split_v3.json` | `ffe288f2…` | no `prereg_snapshot` row; equals FREEZE `81ccfa2a…`'s `split_sha256`, and `split.verify_split_file` checks it |
| `orbit_arch_v2_amendment.md` | `5001373d…` | `51a841e48437` |
| `orbit_arch_v2_lead_rulings.md` | `0a554541…` | `51a841e48437` |
| `orbit_round3_amendment.md` | `9d36c115…` | `50b4ded1e96d` |
| **`orbit_round3_lead_rulings.md`** | `9e177906…` | **`50b4ded1e96d`** |
| **`orbit_round3_lead_rulings_07.md`** | `3fa6a57b…` | **`22141bfb0b65`** |

The values are right, but the comment above `PINNED_DOCS` (l.148) cites the wrong rows (I-2).

## Scoring hash: harmless, and in effect intended

**What happens.**
- `orbit_v2.looks.V2_GLOBS` includes `scripts/data/orbitv2_*.py`.
- So the lock script enters the M2S `frozen_files()` and `scoring_code_sha256`.

**Why it is harmless.**
- The Test-S path does not import the script (no import in `scripts/eval/orbitv2_test_s.py` or `orbit_v2/`).
- The closure test loads every hashed `orbitv2_*` script and requires every repository module it loads to be inside the hash. With the lock present it passes, so the lock's imports (`sentinel/data/chips.py`, `hydrolakes.py`, `orbit/split.py`, `features.py` and others) are already in the hash.
- The script has a `__main__` guard, so it does not belong in `RUNS_AT_IMPORT`.

**What it means.**
- The lock code is frozen with the look.
- An edit after the M2S candidate would change the code hash and the look would refuse.
- That fits O30, which requires the lock before the candidate, and the loader contract, which requires an exact re-run of these keys-only functions.
- The script must therefore be final before the candidate is built.

## M2's GLORIA flag

**Confirmed: neither v1 nor A0 saw GLORIA.**
- In the selected configuration `satwq_v5_noaug_ssl3` (`configs_tried` record of `s0`), `pretrain.enabled` is false and SSL is on (pixel sets).
- `a0.yaml`'s base block resolves to the same configuration.
- `orbitv2_arm.py` reads `data.gloria_rows` only when pretraining is enabled.

**Which comparator uses GLORIA.**
- Only `orbit_v2.comparators.gloria_training` uses `data.gloria_rows`. That is the **descriptive** MDN-GLORIA, never a claim comparator.

**So the GLORIA exclusion is a conservative guard, not a leakage requirement.** It applies equally to every model, so it favours none. I agree it stays.

## Mutations (15, all killed)

| Area | Mutations |
|---|---|
| Row id and reading | row-id field order; reader label check removed; merge check off |
| C-1 | representative keys only; WQP representative site only |
| O2, dev_v5m | radius 50 m; fit cell only (no inner) |
| O2, GLORIA | excluded entirely; unlabelled samples included; any role; inner-block rule dropped |
| Outputs and registration | mode 0644; second registration allowed |
| Pins and R-9b | pinned-file check off; R-9b check off |

## Low and Info

**L-1. Two places predate GLORIA.**
- The record's `"label_values_read": false` should say that GLORIA label **presence** was read, as booleans.
- The registry row's `notes` still list only C-1 and the dev_v5m O2 rule.

**L-2.** The docstring's rationale for the GLORIA rule says v1's and A0's weights "come from a pretraining that saw GLORIA". As shown above, they did not. The rule should be described as a conservative guard.

**L-3.** `dev_v5m/info.json` is read without a pin. It is used only for the recorded-sha check, which compares it with a pinned value, and for the descriptive C-1 comparison counts.

**I-1.** `pq.read_table(..., filters=GLORIA_ID in ids)` decodes whole row groups before filtering. Other GLORIA samples' target values therefore pass briefly through arrow memory, and none is kept. This is no wider than `data.gloria_rows`, which reads the whole table in every training run. GLORIA is training data, not a Test-S label.

**I-2.** The comment above `PINNED_DOCS` cites "stamp rows 2921…/50b4ded1e96d; lead rulings 07 9e17…":
- `2921bb1ca000` is the **Sonde** snapshot; the arch-v2 stamp is `51a841e48437`.
- `9e17…` is `orbit_round3_lead_rulings.md`, not `_07`, whose sha is `3fa6a57b…`.

The pinned values are all correct.

L-1, L-2 and I-2 change only text. If M2 fixes them, the new sha needs a one-line re-check; no logic review is needed.

## Evidence

All of it is in the reviewer's scratchpad: `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/atlas/`.

| What | Files |
|---|---|
| Snapshots | `tsl/` (final), `tsl_pre/` (before the GLORIA change) |
| Tests | `tsl_tests.log` |
| Mutations | `mutate_tsl.py`, `tsl_mut.txt` |

## Addendum, 2026-12-09 01:40 EST (from `date`): re-check of the text fix

**Files.**
- `scripts/data/orbitv2_testS_lock.py`: `33de275cb5faaabaa014db4d62d07cc339062b2d25fb9c72c4e81381916d7907` (was `ea120c26…`).
- `tests/test_orbitv2_testS_lock.py`: `3beee3aa3fbd150d461c0ec5806a06ab71dc1b454b20b280d69e00e50ffdb4f9` (was `e15b4c3a…`).

**Verdict: PASS.** The change is limited to the three text items and the one test assertion. The logic is unchanged.

**Diff against my reviewed snapshot:**
- **L-2.** The docstring now describes the GLORIA rule as a conservative guard: neither v1 nor A0 saw GLORIA.
- **I-2.** The `PINNED_DOCS` comment now names stamp rows `51a841e48437`, `50b4ded1e96d` and `22141bfb0b65`, and says the split file is pinned through the FREEZE.
- **L-1.**
  - A new string constant `LABEL_VALUES_READ` describes the GLORIA presence read.
  - The record's `label_values_read` now carries that string instead of `False`.
  - The registry row's `notes` now name the GLORIA exception and the GLORIA O2 rule.
- **Test.** The one assertion on `label_values_read` now compares with `L.LABEL_VALUES_READ` and checks two phrases.
- Lines were rewrapped. Nothing else changed.

**Logic equivalence.**
- I compared the two scripts' ASTs with every string literal masked.
- They are identical once the new `LABEL_VALUES_READ` assignment is removed and its single use (the record field) is set back to `False`.
- So no rule, pin, read, refusal or output path changed. The only effect is the text of the record field and of the registry notes.

**Tests:** 31/31 lock tests pass, and all 29 `test_orbit_v2_looks.py` tests pass, including the closure test.
