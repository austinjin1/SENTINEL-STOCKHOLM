# SENTINEL-Orbit: review of the Test-L binding-MDE script (§6.5, O41 Q5) and the m2l_power pin set

- **Reviewer:** independent reviewer (AI-assisted).
- **Date:** 2026-12-14, 21:13 EST, from `date`.
- **Rules applied:**
  - `orbit_round3_amendment.md` §6.5 ("Binding status");
  - O41 Q1 (claim set) and Q5 (binding MDE);
  - O44 (chl-a gbm_hist bag, re-formed R-10);
  - O45 (bundle acceptance, row `3ad07af16478`);
  - O24–O26 (K2 cell);
  - O23 R-3 (control row);
  - P3-1 (code pin).

## Under review

| File | sha256 | Note |
|---|---|---|
| `scripts/adhoc/orbit/orbit_r3_m2l_power.py` | `dbb06a05753401aa01bdb6ead40cc9dc9e782bd3f7e323da9b3ea750a6be3ac3` | 700 lines |
| `tests/test_orbit_r3_m2l_power.py` | `4a0b58f700ba92db9529a9e6068abdef0db481d205e0dc86bf818be4c1d19732` | **59 passed** under the audit hook, in both the base and `sentinel2` envs. Real roots were read-only and 0 writes were refused. |
| `scripts/adhoc/orbit/orbit_r3_code_pin.py` | `7c61131dddfb65754e4b76446e5733dd497477a0df473809129a6f716a5dd98b` | Replaces `6400a44d`. This was the lead's added item. |
| M2's dry-run record `<scratchpad>/m2l_power/dry/binding_mde.json` | `331a967cf0f65a8a71b757107e5e5d780becafc4bb511c5a36d0bcdeb0294583` | Used for the spot re-computation (item 5) |

**How I checked.**
- **Reading:** the full script, and the functions it relies on:
  - `claims_l.mde80` and `claims_l.binding_status`;
  - `orbit_v2.claims.paired`, `evaluate._boot_indices` and `evaluate.mdsa_log10`;
  - `units.point_predictions`, `arm_mixture` and `medians`;
  - the look's Atlas column (`orbitv3_test_l.py`: `U.medians(U.arm_mixture(nets))`);
  - `codepin.require_code_pin`.
- **Test run:** the 59 tests, in a scratch copy of the tree.
- **Mutations:** 34 mutants of my own, only in a scratch copy (`atlas/tree13`, I-2 rule). Each ran under the audit hook with the **real** `SENTINEL_RUNS`, and I recorded every refused write.
- **Pin writer:** `--dry-run` of all five sets.
- **What I did not do:** run `--write` or `--register`, write a pin or registry row, or read any Test-L or test-role value. The only real files the tests read were the SRF/RSR files that the code pin hashes.

## Verdict: PASS WITH FIXES (1 fix, F-1, to the pin entries; the statistic is correct)

The formula and its inputs follow §6.5 and O41 Q5 exactly:
- the natural K2 cell, the 3-unit ensemble and the look's own bootstrap;
- SD ddof 1, B_val as role blocks and B_test 245 / 229;
- the maximum over exactly the Q1 claim set.

Run-once, the control row and `--write ⇒ --register + code pin` are enforced and tested. Test isolation holds under every guard mutant.

The one fix is this: the code-pin entry set for this run covers only the power script's own static closure. It misses five repository modules that the run executes through the path-loaded comparator script and K2 script (F-1).

## 1. Formula against §6.5 and O41 Q5 — PASS

| Element | Ruling | Script | Verdict |
|---|---|---|---|
| Cell | Q5(a): natural Landsat val cell; §6.5: val × Landsat × ≤ 2023 | `SEL.landsat_cell` (K2's own function, from K2's script at K2's sha). Row count = k2.json `cell.n_rows` (44,702). Every labelled row: `N_LABELLED` 14,632 / 33,421, equal to k2.json `k2.targets.*.n`. Rows are refused unless `role == val`, kind `aq`, and bundle rows in table order. | OK |
| Weighting | natural (Q5(a)) | Every labelled row with equal row weight. Atlas / comparator / label non-finite → refused, not dropped (`target_rows`). | OK |
| Arm | Atlas = the reported 3-unit ensemble | `units.point_predictions(level "arm")` = `medians(arm_mixture)`. This is the same object as the look's `CLL.ARM` column (`orbitv3_test_l.py:211`). Tested by `test_arm_is_the_3_unit_ensemble_mapped_to_table_rows`. | OK |
| Difference | paired MdSA(Atlas) − MdSA(c) | `boot_draws` uses the expression and draws of `claims.paired`. `paired_with_se` refuses unless `claims.paired` reproduces the point value, both percentile limits and p exactly. The SE does not depend on the sign. Mutant P5 (sign flipped) was killed. | OK |
| Bootstrap | role-block, B 10,000, seed 0 | `N_BOOT, SEED = 10_000, 0`, asserted against `claims_l` at import. Seed passed through; P23 killed. | OK |
| SE | SD of the draws | ddof 1. Mutant P2 (ddof 0) was killed. | OK |
| SD_block | SE × √B_val | B_val = `nunique(blocks)` of the target's labelled cell rows. It equals `n_clusters` of `paired` (249 / 253 in the dry run). Mutant P1 (rows instead of blocks) was killed. | OK |
| z | z₀.₉₈₇₅ + 0.8416 | `Z_ALPHA = 2.241402727604947` = `scipy.stats.norm.ppf(0.9875)` to the last digit (I checked). `Z_POWER = 0.8416`, exactly as §6.5 writes it (exact value 0.84162). | OK |
| B_test | 245 / 229 | `claims_l.B_TEST`, refused if different (`binding_status`) | OK |
| Maximum | over every Q1 claim comparator | `target_rows` refuses any set other than `CLAIM_COMPARATORS[t]`: chl-a = 6 bundle + Hanly; Secchi = 6 + Hanly + Rubin. Both `binding_entry` and `claims_l.binding_status` re-check the set and re-derive the maximum. Mutants P3 (min) and P4 (D3 dropped) were killed. | OK |
| Status | ≤ 5.0 / 3.5 → confirmatory; Holm stays 2 | `claims_l.binding_status` re-derives each MDE from its SE and checks the flag. The test is inclusive (≤); P24 (<) was killed. `DIVISOR` 2 is recorded. | OK |

## 2. Inputs — PASS

| Input | Required | Found |
|---|---|---|
| Comparator bundle | O45: SHA256SUMS `8a817e6b…`, val_preds `f3949367…` | The script pins both in full. I confirmed both against the real bundle and the O45 text. `BL.load` verifies every file. The parity record must have passed. The manifest must carry O44's `bd4d90b0` bag (`o44_deterministic`) and the re-formed R-10. Each array must equal its content sha (dry3). R-10 must equal `average_log10(mdn_b_hist, gbm_hist)`. |
| D3 `k2_preds` | registry rows `6eb219a21bd3`, `15034a2dd04e`, `4faed9704ae1` | Each file is at the `preds_sha256` of its rows (`683f95f2…`, `6c4c1447…`, `9ef3a9df…`) and at the pinned sha. The row must name the file. The matchup ids are exactly the cell's labelled rows, with the same block, sensor and labels (≤ 1e-9 log10; 0.0 in the dry run). The registered K2 MdSA must be reproduced: 100.5211 / 44.2993 / 49.8788, all matching the dry run. |
| Atlas | k2.json `089b76ea…` `extra.atlas_preds_sha256` | `SEL.atlas_preds_sha256` must equal it, and it is re-checked after assembly. In the dry record all 9 equal k2.json's. |
| Comparator script | `2dd18694` | Loaded by path at that sha. It loads K2's script at K2's sha and k2.json at `089b76ea`. |
| Labels / cell | K2's | `tab.y_log` from the comparator script's `load_table` (K2's loader). `guard_table` excludes every Test-L id and every test-role row (dry record: roles {train, val}). `k2_crosscheck` requires each seed unit's MdSA to equal k2.json's **exactly**, and the K2-bag GBMs to equal it too. This holds in the dry record. |

## 3. Write paths, once-only, control row, mode rules — PASS

- **`--write`:**
  1. it needs `--register` (P8 killed);
  2. `codepin.require_code_pin` runs first, before anything is read (P9 killed; `test_write_refused_without_code_pin`);
  3. it takes neither `--out` nor `--bundle`;
  4. it is refused if any `orbit_round3/m2l_binding_mde` row or the output exists (P6 killed). The output does not exist now, and the registry has 0 such rows (checked 21:07);
  5. the control row `run_started` is written before `compute` reads any validation row (P27 killed);
  6. then `binding_mde.json` is written with O_EXCL, 0444 (P11 and P12 killed);
  7. then 15 + 2 rows. Each value is finite-checked (P21 killed), and `allow_nan=False` already stops a NaN from reaching the file.
- **`--dry-run`:**
  - `--out` is required and must not be under `RUNS_ROOT` (P10 killed);
  - an existing output is refused (P34 killed);
  - no registry row is written (P26 killed);
  - `--register` is refused.

## 4. Test isolation (the I-1 fixture) — PASS

- **The fixture.** `_isolate` is autouse. It redirects the following into `tmp_path`:
  - `paths.RUNS_ROOT` and `paths.REGISTRY_PATH`, which `log_result` and `read_registry` resolve at call time;
  - every import-time path constant (`OUT_DIR`, `OUT_FILE`, `BUNDLE_DIR`, `D3_ROOT`, `ATLAS_ROOT`).

  After each test it asserts that the real output folder is absent and that no `m2l_binding_mde` row was appended.
- **The old I-1 test is fixed.** `test_dry_run_scratch_only_and_no_registry` now refuses a `--out` under the *redirected* root, so under P10 the write lands in tmp.
- **Under mutation.** All 34 mutants ran with the real `SENTINEL_RUNS`, under the audit hook. Result: **0 writes refused** (none attempted outside the scratchpad), and the scratch tree's registry copy never grew.

## 5. Spot re-computation from the dry record — PASS

- **MDE80.** From each row's (se, n_blocks_val, b_test), MDE80 = (2.241402727604947 + 0.8416) × se × √B_val / √B_test. This reproduces all 15 recorded values to 4 decimals. Examples:
  - chl-a gbm_pooled: 3.08300 × 4.28350 × √249 / √245 = **13.3134**;
  - Secchi Hanly: 3.08300 × 3.18762 × √253 / √229 = **10.3296**.
- **Point differences.** val_diff = MdSA_atlas − MdSA_comparator exactly, for every row.
- **Maximum.** The maximum is gbm_pooled (chl-a) and Hanly (Secchi), as recorded. Both are above their effects, so both are DESCRIPTIVE.
- **Provenance of the record.** It carries:
  - script sha `dbb06a05`;
  - bundle `8a817e6b` / `f3949367`;
  - D3 `683f95f2` / `6c4c1447` / `9ef3a9df`;
  - k2.json `089b76ea`;
  - comparator script `2dd18694`.
- **I judged the code, not the outcome.** The dry run and the `--write` run share hash-pinned inputs and a fixed seed, so the write run has no degree of freedom left. I did not re-derive the SEs from the validation rows. My own trace of the load path exceeded the time limit in the comparator review, and the dry record's exact K2 cross-check covers it.

## Findings

**F-1 (fix before the pin is stamped): the code pin misses five modules the run executes.**

`require_code_pin((SCRIPT_REL,))` and the new `SETS["m2l_power"]` both pin the **power script's own static closure**: 65 files with the data pins. The run also executes the comparator script and K2's script, which are loaded by path and are only sha-checked inline. Through them it imports repository modules that are in neither closure:
- `sentinel/models/orbit_v2/devm.py`, reached through `load_table` → `DM.load`, which builds the Atlas table and labels;
- `sentinel/models/orbit_v2/arm.py`, reached through `SEL.assemble_atlas` → `V2ARM.config_hash`;
- `sentinel/core/seed.py`, `sentinel/models/orbit/ssl.py` and `sentinel/models/orbit_v2/lakeset.py`, imported through those two.

P3-1 asks the pin to cover every file the run imports. The O44 driver already handles this: its `PIN_ENTRIES` and the m2l_o44 set list the comparator script as an entry.

**Fix.** Make the entries `("scripts/adhoc/orbit/orbit_r3_m2l_power.py", "scripts/adhoc/orbit/orbit_r3_m2l_comparators.py", "scripts/adhoc/orbit/orbit_r3_atlas_selection.py")`. Use the same tuple in two places:
- the script's `require_code_pin` call;
- the `SETS["m2l_power"]` line of `orbit_r3_code_pin.py`.

I checked with `codepin.files_for`: the closure grows from 59 to 66 files, adding exactly the two scripts and the five modules above.

**Risk today is low.**
- All five modules are at their round3-pin sha (`d48a0d370d66`; the dry-run map is identical to it).
- `k2_crosscheck` would catch a changed loader, because the units' MdSA must equal K2's exactly.

The fix is about what the pin covers, not about correctness. It changes the script's sha, so it needs a short re-check: the diff and a pin dry run.

**N-1 (note): `k2_crosscheck` has no synthetic test.**
- Mutant P25, which turns off the seed-unit equality, **survived**.
- `compute` and `verify_inputs` are also only reached through stubs.
- The real dry run passed the cross-check (units equal to K2; GBM bags equal).

A small synthetic test of `k2_crosscheck`'s refusals would close this. It is not blocking.

**N-2 (note): two redundant guards survive.**
- P7: the second `refuse_second_run`, just before the control row. It matters only for a concurrent run, and O_EXCL on the output still applies.
- P33: the comparator-set check in `verify_bundle_files`. `load_val_preds` independently requires the exact pinned array set and content shas.

Both are defence in depth.

**N-3 (note): a crash after the control row blocks any retry.** This follows the O23 R-3 pattern, as in K2. A failed `--write` after `run_started` leaves one `m2l_binding_mde` row, so a re-run needs a lead ruling. That is intended, and the lead should know it before the run.

**N-4 (note, outside this script): the chl-a `gbm_hist` and `r10` cross-check values.** In the dry record, `comparator_minus_k2` is exactly 0.0 for chl-a `gbm_hist` and `r10`. The O44 deterministic bag reproduces K2's bag's MdSA on this cell, so it is reported, not enforced (O41 Q2). This is informational only.

**N-5 (note): the comparator bundle files are mode 0664.** In `sentinel_runs/orbit/v3/comparators_L`, the files are 0664, not 0444. The power script verifies them by SHA256SUMS and the O45 pins, so nothing depends on the mode. The lead may want them read-only before the stamp.

## Lead's added item: `orbit_r3_code_pin.py` `6400a44d` → `7c61131d` — PASS (subject to F-1)

- **The diff.** `diff code_pin_6400a44d.py orbit_r3_code_pin.py` shows exactly one change:
  - the m2l_o44 line gains a trailing comma;
  - one new line is added: `"m2l_power": ("scripts/adhoc/orbit/orbit_r3_m2l_power.py",)}`.

  The file is 0444.
- **Dry runs.** `--dry-run --set X`, under the audit hook, with 0 writes refused. Each map was compared with its registered pin, file by file and sha by sha:

| Set | Pin row | Files (pin / dry run) | Identical |
|---|---|---|---|
| round3 (latest) | `d48a0d370d66` | 76 / 76 | yes |
| d3 | `eb2d16bb5a1f` | 49 / 49 | yes |
| m2l_comparators | `592a91580e16` | 59 / 59 | yes |
| m2l_o44 | `ff282528bab0` | 60 / 60 | yes |
| m2l_power (new) | — | 65 | — (F-1: should be 72 with the two script entries) |

If F-1 is taken, the writer's m2l_power line changes again, and its re-stamp should wait for that.

## Mutants (scratch tree only; real `SENTINEL_RUNS` under the audit hook; 0 writes refused in all 34)

- **Killed (31):**
  - P1 B_val = rows;
  - P2 ddof 0;
  - P3 min;
  - P4 no D3;
  - P5 sign;
  - P6 no registry refusal;
  - P8 `--write` without `--register`;
  - P9 no code pin;
  - P10 scratch guard off;
  - P11 no O_EXCL;
  - P12 no 0444;
  - P13 SHA256SUMS pin off;
  - P14 val_preds pin off;
  - P15 O44 check off;
  - P16 D3 sha off;
  - P17 label tolerance off;
  - P18 labelled count off;
  - P19 role/kind off;
  - P20 Atlas sha off;
  - P21 finite check off;
  - P22 `paired` reproduction off;
  - P23 seed fixed to 0;
  - P24 strict <;
  - P26 dry run registers;
  - P27 control row after compute;
  - P28 D3 row set off;
  - P29 comparator script unpinned;
  - P30 D3 MdSA off;
  - P31 parity off;
  - P32 R-10 off;
  - P34 dry output-exists off.
- **Survived (3):** P7 and P33 (N-2), and P25 (N-1).
- **Afterwards:** the repo files are unchanged (`dbb06a05`, `4a0b58f7`), and the scratch tree is restored.

---

## Addendum 1 — F-1 re-check (2026-12-14, 21:23 EST, from `date`)

### Files

| File | Before → now | Diff (checked against my reviewed copies) |
|---|---|---|
| `scripts/adhoc/orbit/orbit_r3_m2l_power.py` | `dbb06a05` → `a4b91b3ad8d365608dec14142eda2ca9abacb7de30b38d4d357dfe3f9d102164` | Adds a comment, `K2_SCRIPT_REL`, and `PIN_ENTRIES = (SCRIPT_REL, CMP_SCRIPT_REL, K2_SCRIPT_REL)`. The `--write` call is now `CP.require_code_pin(PIN_ENTRIES, …)`. Nothing else changed. |
| `tests/test_orbit_r3_m2l_power.py` | `4a0b58f7` → `c8b21b9c2e6af346eb51590c198f7025fc5163ac2039f0da9733ddaebc92f3b8` | The order test expects the 3 entries. New `test_f1_pin_set_matches_the_script` requires the writer's `m2l_power` line to equal `PIN_ENTRIES`. Nothing else changed. **60 passed** under the audit hook (`sentinel2` env, real roots read-only, 0 writes refused), in a fresh scratch tree (`atlas/tree15`). |
| `scripts/adhoc/orbit/orbit_r3_code_pin.py` | `7c61131d` → `8a1f405c96909018f3546086f838f5c77520298268bc3f92fa7eaff87565da8e` (0444) | Only the `m2l_power` line changed. It now lists the same three entries. |

### Pin dry runs

`--dry-run --set X` ran under the audit hook, with 0 writes refused. Each map was compared file by file and sha by sha with its registered pin:

| Set | Pin row | Files (pin / dry run) | Identical |
|---|---|---|---|
| round3 (latest) | `d48a0d370d66` | 76 / 76 | yes |
| d3 | `eb2d16bb5a1f` | 49 / 49 | yes |
| m2l_comparators | `592a91580e16` | 59 / 59 | yes |
| m2l_o44 | `ff282528bab0` | 60 / 60 | yes |
| m2l_power | (none yet; the previous pin is `ff282528bab0`) | — / **72** | — |

### Coverage of the 72-file list

The list is 64 `.py` files plus the 8 data pins. It holds the power script at `a4b91b3a`, the comparator script at `2dd18694`, and K2's script at `dbfc0289` (= the comparator script's `K2_SCRIPT_SHA256`). It also holds the five modules F-1 named, each at its round3-pin sha:

| Module | sha |
|---|---|
| `orbit_v2/devm.py` | `d2b11a5a` |
| `orbit_v2/arm.py` | `542fcea5` |
| `core/seed.py` | `b4dc8bd4` |
| `orbit/ssl.py` | `6b294829` |
| `orbit_v2/lakeset.py` | `bcd574db` |

Why I judge it complete:
- **Function-level imports are followed.** The static closure follows imports inside function bodies. `devm.py` comes in only through `load_table`'s function-level import, which demonstrates it.
- **Every path-based load is an entry or covered.** Among the 64 files, only three load code by path:
  - the power script loads the comparator script, now an entry;
  - the comparator script loads K2's script, now an entry;
  - `codepin.py` loads the closure tool, which is the same tool every pin uses.

  No file uses `import_module`, `__import__`, `exec` or `runpy`.
- **Limit of this check.** I did not run the 16-minute dry run under an import trace. The check is static, plus that grep.
- **Outside the pin, by convention.** Repository data files read at run time are outside the code pin, as in every set. An example is `orbit_split_v3.json` via `split.py`. These are pre-registration files under the stamp, or inputs the script hashes itself.

### Mutants

These ran in scratch `tree15` only (I-2 rule), with the real `SENTINEL_RUNS`, under the audit hook:

| Mutant | Result |
|---|---|
| `PIN_ENTRIES` reduced to the power script | killed (`test_f1_pin_set_matches_the_script`) |
| `require_code_pin((SCRIPT_REL,), …)` | killed (`test_real_run_order_control_row_first_then_record_then_rows`) |
| Writer `m2l_power` line missing K2's script | killed (`test_f1_pin_set_matches_the_script`) |

All three refused 0 writes. The scratch copies were restored afterwards (`a4b91b3a`, `8a1f405c`).

### Verdict: PASS — F-1 closed

The script, the tests and the writer are ready for the lead's re-stamp of the writer and the `--set m2l_power` pin. Notes N-1 to N-5 stand as recorded and are non-blocking. The writer's `m2l_power` line gives 72 files, and the script's own check computes the same map, because `test_f1` ties the two together.
