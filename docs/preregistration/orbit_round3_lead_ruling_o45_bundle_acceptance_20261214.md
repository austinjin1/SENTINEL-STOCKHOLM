# M2 SENTINEL-Orbit, round 3: lead ruling O45, accepting the M2L comparator bundle (2026-12-14)

**The facts.** These come from M2's report, checked by the lead on disk.
- The `--write` of `orbit_r3_m2l_comparators.py` (pin `592a91580e16`, stamp `79fd5fea4b0b`) finished. Its `parity.json` reports passed = True, mode write, and 46 of 46 checks true. Those include the 24 `same_as_dry_run` prediction-sha checks.
- `val_preds.npz` is byte-identical to dry3's: `f394936764ab48b3…`.
- All 72 model files are identical to dry3's, line for line in SHA256SUMS.
- The final SHA256SUMS is `8a817e6b97e9266d…`, and it verifies on all 78 files.

**The condition I set was wrong.** My GO required the bundle's SHA256SUMS to equal dry3's `38ff9a18`. That can never hold, because the manifest and the parts files record run metadata:
- fit times;
- the GPU index;
- the mode;
- the script sha (`b00dd1e9` → `2dd18694`; the reviewed change touched only the O44 disclosure string);
- the disclosure.

M2 stopped at the interim mismatch, as required, and let finalize finish its prediction-level comparison.

## Ruling

1. **The bundle is ACCEPTED as reproducing dry3.** The criterion is that every prediction sha, `val_preds.npz` and every model file is identical, with differences confined to the recorded run metadata.
2. **Corrected condition for any future bundle comparison:** model files and prediction hashes must be identical, and metadata is excluded.
3. **The O44 driver (`orbit_r3_m2l_o44.py`)** pins this bundle: SHA256SUMS `8a817e6b97e9266d…`, plus a check that `val_preds.npz` = `f394936764ab48b3…`.
   - **Option (b):** the driver runs `--plan` to scratch first (validation rows only, no registry write), and the result is pasted while the driver's review runs.
   - **Then:** review, pin `--set m2l_o44`, lead stamp, and one `--register` run.
