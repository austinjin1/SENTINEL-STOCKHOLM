# Re-check: M1 SENTINEL-Sonde code-pin entry 20 (IV snapshot; the entry-19 verify's A1 and A2)

**Date:** 2026-12-14. Every time below is UTC and comes from `date -u` during the check:
- the check started at 09:13:22Z;
- the gates ran at 09:14:34Z;
- the check of the real per-site files ran from 09:15:22Z to 09:16:22Z;
- the full suite and the end-of-check pin comparison finished at 09:20:43Z;
- this file was written from 09:20:51Z.

**Reviewer:** the independent Claude agent of the earlier M1 reviews. The check was read-only:
- no file was edited except this one;
- no registry row was written;
- nothing was fitted, and nothing was assembled.
- **What was read:**
  - **Unit runs:** CPU, synthetic rows.
  - **The real per-site Chronos files:** their metadata only (site, mode, targets, code-pin row, row indices, hourly sha). `qm` and `ym` were never read.
  - **The sites' hourly parquets:** hashed only, never parsed.

**Entry under check:**
- `docs/preregistration/sonde_round3_codepin_20.md`, sha256 `e0d720c8…` (equal to `extra.file_sha256`);
- row `94b9c8b69587` (09:12:42Z);
- supersedes entry 19 (`1856406ea41a`). Entries 18 and 19 were stamped `c94ca0ae6bad`, which requires A1 and A2 before any Chronos assembly.

**Integrity:**
- The development gate passes on entry 20's 75 pins: 68 files, 2 dirs, 3 packages and 2 environment freezes. Every executed `sentinel` module is pinned.
- **The snapshot gate (F10) now passes.** `manifests/sonde_hourly_round3.json` is pinned in data and verify (`a665b871…`) and matches the disk.
- No sonde row follows entry 20. No fold, no `folds.json` and no assembled Chronos file exist.
- At 09:20:43Z all 42 code pins and all 68 verify files matched the disk.

**The pin diff (19 → 20):**
- **Code:**
  - `sonde_r3_cv.py`, `padron.py`, `test_sonde_r3_chronos_sites.py` and `test_sonde_r3_padron.py` changed;
  - new: `test_sonde_r3_chronos_assembly.py`.
- **Data:** the snapshot manifest is added.
- **Unchanged:** dependency and external pins.

The entry-19 copies came from my hash-verified entry-19 scratch tree (driver `784adfc2…`, padron `37e89a27…`).

**Tests:** 4 threads, `nice -n 15`, one run at a time.

## Verdict: **PASS**

A1 and A2 are implemented and tested. All 14,352 existing per-site files pass the new checks. Nothing else changed. The three Low notes below can wait for a later entry, but note 1 should land before the top-up run and the first assembly.

| Item | Entry 20 | Evidence | Status |
|---|---|---|---|
| **A1: the §2.8 parity record for Chronos-2** | `phase_chronos` writes `parity(…, "chronos2_zs", mode, phase="assemble")` for every fold, mode and target. It records:<ul><li>the assembled out-of-fold rows' sha;</li><li>the `gefs_bc`, folds, hourly-listing and same-sensor hashes;</li><li>the snapshot sha;</li><li>the site files' code-pin rows and the legacy count;</li><li>an aggregate of the per-site hourly shas;</li><li>`n_oof_with_forecast`;</li><li>the combo's GPU minutes, from `segments.jsonl` plus `segments_capped.jsonl` (`chronos_gpu_minutes`), flagged as shared across folds.</li></ul> | `test_a1_assembly_writes_the_parity_record` checks the arm, phase, rows sha, input hashes, code-pin rows, counts and GPU minutes (10.5 + 4.25 + 44.0 = 58.75). It fails on entry 19's code. | **Done.** See note 4. |
| **A2: per-site files carry their hourly sha** | `phase_chronos_sites` records the sha256 and path of the site's hourly parquet (the merged link's target) at prediction time. | `test_a2_site_files_record_their_hourly_sha256` runs the real per-site phase with a fake pipeline. It fails on entry 19's code. | **Done** |
| **A2: the assembly checks every file** | `check_site_file` and the hardened `assemble_oof` reject a file whose:<ul><li>code-pin row is neither the governing row nor one with identical Chronos-relevant pins (`chronos_rows_ok`; a pin missing in either row fails);</li><li>site, mode or targets are wrong;</li><li>rows repeat a (si, ti) or carry another site's index;</li><li>hourly sha differs from the finalised manifest (round-3 tier) or the older tier's D-10 manifest. The older tier wins for a site in both, as in `merged_hourly_dir`;</li><li>sha is missing and whose row is not a legacy row.</li></ul>It also refuses an out-of-fold row filled twice or left empty. All rejections are listed in one error, and no output is written. | **Tests:** the 8 bad-file kinds of `test_a2_assembly_rejects_a_bad_file` raise and write no `oof_…npz`. These cover my three entry-19 probes: the duplicate row, another site's index, another mode or target.<br>**On entry 19's code:** all 14 new tests fail. 9 of the failures are "DID NOT RAISE": the 8 bad kinds plus the file without a sha.<br>**The pin list:** `test_a2_the_pins_cover_the_per_site_import_closure` checks it against a fresh interpreter's import closure. The function-level imports on the path (prep, nwp, sonde_splits, hydromet.physics, sonde.data) are all pinned too; I checked them by grep. | **Done** |
| **A2: legacy files (no sha, row `1856406ea41a`)** | A legacy file passes only if all three hold:<ul><li>the site's merged parquet resolves to the manifest's file;</li><li>its sha equals the manifest's;</li><li>it is no newer than the site file.</li></ul>This rests on the IV pull writing each built site once, atomically, which I verified at entry 19. | **The test:** `test_a2_legacy_files_pass_only_by_the_mtime_and_manifest_rule` covers a newer parquet and changed content.<br>**`chronos_rows_ok(entry 20)("1856406ea41a")`** = (True, '') on the real registry.<br>**The real files** (`check_e20_prodfiles.py`, the driver's own `check_site_file`, the real manifests and registry):<ul><li>all 9 combos, 14,352 files, all of them legacy files;</li><li>**0 rejected**, no stray `.tmp`, no site outside the manifests;</li><li>1,871 parquets hashed, each matching its manifest.</li></ul>The index check used each file's own first index, because the cube is not built here. | **Done** |
| **The TFT loads batches synchronously** | `padron._TFT_TRAIN["loader_threads"] = 0`, for P1 and P2. The RNN-ED keeps 2. | **Result-neutral:** the S5-2 test shows the TFT bitwise with 0 and 2 loader threads. **The new assertion** in `test_sonde_r3_padron.py` checks both configurations. | **Done.** See note 3. |
| **The diff: nothing else changed** | **The driver:**<ul><li>`build_sites` also returns `hourly_dir`;</li><li>the per-site loop also records the hourly sha and path;</li><li>new: the `CHRONOS_*` constants, `chronos_rows_ok`, `hourly_expected`, `check_site_file` and `chronos_gpu_minutes`;</li><li>the hardened `assemble_oof`;</li><li>the parity call in `phase_chronos`.</li></ul>**Elsewhere:** `padron.py` (the TFT loader setting and a comment only); test (c) adapted to the new signature; one Padrón assertion. | Full diffs against the hash-verified entry-19 copies | **Nothing undeclared** |

**Full suite on entry 20:** all **158** round-3 tests pass, across 17 files:
- templates 6, score 7, guard 18, ensemble 4, nets 9, cv 8;
- chronos 4, chronos_sites 5, chronos_assembly 14, padron 22, mf2lstm 11, gbm 12;
- review_fixes 5, sensor_mask 15, loss_exact 7, prefetch 4, resume 7.

## Notes (Low or Info, not blocking)

1. **Low. The Chronos-2 weights are pinned nowhere.** The local Hugging Face snapshot `amazon/chronos-2` (`29ec3766…`, `model.safetensors`) is in no code-pin entry and not in `CHRONOS_VERIFY_PINS`. I missed this in earlier reviews. The `sentinel2` freeze pins the library version but not the weights. Loading is `local_files_only`, so the cache is unlikely to change, but a per-site file's validity across entries rests on it.
   - **Fix:** pin the snapshot's `model.safetensors` and `config.json` in the next entry, and add them to `CHRONOS_VERIFY_PINS`.
   - **When:** best before the top-up run and the first assembly.
2. **Low. The driver is not among the Chronos-relevant pins.** A later change to `build_sites` or the per-site loop, for example its prediction arguments, would not invalidate older files. The assembly re-derives the rows, which catches a change of row rule, but nothing else.
   - **19 → 20:** the per-site loop changed only by recording the sha. I checked this by diff, so accepting the legacy row is sound.
   - **Fix:** a later entry could hash the source of the per-site functions, or declare each driver change Chronos-neutral.
3. **Low. The TFT loader change has no lead ruling.** It departs from S5-2's "every arm equally" for cost only, and results are unchanged. The lead's instruction is recorded only in M1's events log (22:38:35Z, 2026-12-08). The lead may want it in the stamp.
4. **Info. GPU minutes appear once per fold.** Each fold's parity record repeats the combo's total GPU minutes, flagged `shared_across_folds`. Count it once for S-4.
5. **Info. Some combos miss later-pulled sites.** They hold 1,445 to 1,803 site files. The assembly raises on any missing out-of-fold site file, and top-up files will carry the sha.

**Reviewer artefacts** (scratchpad, not pinned):
- `tools/check_e20_prodfiles.py`;
- outputs in `rv20_results/` (the entry-19-code run and the suite).
