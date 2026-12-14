# Quick verify: M1 SENTINEL-Sonde code-pin entry 21 (the Chronos-2 weights pinned as data)

**Date:** 2026-12-14. Every time below is UTC and comes from `date -u` during the check:
- the check started at 09:26:40Z;
- the weights check ran at 09:27:26Z;
- the check of the real per-site files ran from 09:28:07Z to 09:29:45Z;
- the suite, the gates and the end-of-check pin comparison finished at 09:36:07Z;
- this file was written from 09:36:14Z.

**Reviewer:** the independent Claude agent of the earlier M1 reviews. The check was read-only:
- no file was edited except this one;
- no registry row was written;
- nothing was fitted or assembled.
- **What was read:**
  - **Unit runs:** CPU, synthetic rows.
  - **The Chronos-2 model:** loaded once on CPU, to compare its parameters with the pinned file.
  - **The per-site Chronos files:** metadata only.

**Entry under check:**
- `docs/preregistration/sonde_round3_codepin_21.md`, sha256 `902a2962…` (equal to `extra.file_sha256`);
- row `ee4f4f451b55` (09:26:24Z);
- supersedes entry 20 (`94b9c8b69587`), which is stamped `b1ddc789390c`.
- It answers low note 1 of my entry-20 re-check.

**Integrity:**
- The development gate passes on entry 21's 78 pins: 71 files, 2 dirs, 3 packages and 2 environment freezes. Every executed `sentinel` module is pinned, and the snapshot gate passes.
- No sonde row follows entry 21. No fold, no `folds.json` and no assembled file exist.
- At 09:36:07Z all 43 code pins matched the disk.

## Verdict: **PASS**

| Item | Evidence | Status |
|---|---|---|
| **The pinned weight hashes equal the files actually loaded** | **The pins:** three data and verify pins: `refs/main` (`24c13bbc…`, naming `29ec3766…`), the snapshot's `config.json` (`ef1143bf…`) and its `model.safetensors` (`ddcda3c7…`).<br>**The cache:** `sentinel_runs/hf_cache/hub/models--amazon--chronos-2` holds one snapshot. `hf_hub_download(local_files_only)`, as `load_pipeline` uses it, resolves both files to exactly the pinned paths, and their sha256 equal the pins.<br>**The model:** `load_pipeline(device="cpu")` has 170 parameter tensors. They equal, bitwise, the 170 tensors of the pinned `model.safetensors`, none extra and none missing.<br>**Through the symlink:** the weights file is a link into the hub-level blob store (`hub/blobs/ea/ea9c…`). The pin hashes the content through the link, and the blob dates from 2026-10-22, before any Chronos run. | **Done** |
| **Every existing per-site file is still accepted** | **The Chronos pins are unchanged**, so the legacy row passes: `chronos_rows_ok(entry 21)("1856406ea41a")` = (True, '').<br>**My file check** runs the driver's own `check_site_file`, with the real manifests and entry 21 governing. It accepts all 14,352 files in the 9 combos: **0 rejected**, and 1,874 hourly parquets hashed, all matching. | **Done** |
| **The top-up and the assembly refuse a weights mismatch** | **Both phases run the guard first:** `phase_chronos_sites` and `phase_chronos` call `guard.require_development` before `load_pipeline` and before `assemble_oof` (source order checked).<br>**The guard refuses:** with a simulated different sha for `model.safetensors`, `require_development` raised "Round3GuardError: … 1 pinned dependency/data object(s) of entry ee4f4f451b55 differ: …/hf_cache/…". A changed `config.json` or `refs/main` would be refused the same way. | **Done.** See the note. |
| **Nothing else changed** | **The pin diff (20 → 21):** `scripts/data/sonde_r3_codepin.py` (`63bd48a5…` → `51172c62…`), the new `tests/test_sonde_r3_chronos_weights.py`, three data pins and three verify pins. Nothing else changed, apart from the entry number.<br>**The script's diff:** removing the two constants and the four added lines reproduces entry 20's pinned script exactly (`63bd48a5…`).<br>**The new test:** on entry 20's code its first test fails (AttributeError: no `CHRONOS2_REV`) and its second passes, as declared.<br>**The suite:** all **160** round-3 tests pass, across 18 files (chronos_weights 2; the other 17 files as at entry 20). | **Nothing undeclared** |

**Note (Low, not blocking).** The weights are data pins, not Chronos-relevant pins, and a per-site file does not record its weights.
- **Today this is sound:** every run is guarded against the pinned weights, the cache holds a single snapshot, and its blob predates every Chronos run.
- **If a later entry changed the weights pins:** `chronos_rows_ok` would still accept files written under earlier rows. Such a change should make the weights Chronos-relevant at that point: add them to `CHRONOS_VERIFY_PINS`, keep the current rows as legacy rows, or record the weights sha in each file.

**Reviewer artefacts** (scratchpad, not pinned):
- `tools/check_e21_weights.py`, `tools/check_e20_prodfiles.py`;
- outputs in `rv21_results/`.
