# M1 SENTINEL-Sonde, round 3: lead ruling on the fold-1 GBM lane units and GPU LightGBM nondeterminism (2026-12-14)

**The facts (M1, from command output).** No S-1 value exists, and no fold score has been read.
- **The scratch byte check (entry 22 condition):** temperature lead 6 was refitted through `--units`. Of the 10 quantile models finished, 2 are byte-identical to the stored fit and 8 differ (e.g. q05: 920 trees stored, 718 refit).
- **Same code and data:** the refit ran the same per-unit code on the same data; review `sonde_r3_codepin22_review_20261214.md` verified that the per-unit path is the same call.
- **Cause:** GPU LightGBM training is therefore not bit-reproducible. A sequential refit would also differ from the stored fit.

**The condition I set could not discriminate.** I set "lane outputs count only if the byte check matches". Under GPU nondeterminism no refit, lane or sequential, can match, so discarding the lane units would replace one valid draw with another. I correct the condition before any S-1 or fold score exists.

## Ruling

1. **Option (b): the 11 lane-fitted fold-1 units are ACCEPTED.** They come from the reviewed per-unit code path (entry 22), with the same data, seeds and configuration as the sequential units.
2. **Disclosed with every Sonde result:** "GPU LightGBM (the stamped Q19 recipe) is not bit-reproducible: a same-code refit of one unit reproduced 2 of 10 quantile models exactly. Fold-1 units were fitted partly by parallel lanes and partly sequentially, through the same reviewed code."
3. **Release the stop file.** Let segment 7 finish its predict step. Its prediction step has no stamped time budget and has run beyond the 2-hour job guideline; that is noted, and the run is not killed. Then compute S-1 once and report the rows exactly as registered.
4. **Fold 2 GBM stall** (one model per 26-minute segment):
   - **Now:** wide `--units` lanes under entry 22 on free GPUs, via the lock helper, never GPU 2, segments ≤ 2 h.
   - **Also:** M1 may propose a code entry for the per-segment CPU build and the start-room rule, which change scheduling only, not the fit. That entry needs a review and a lead stamp before use.
   - **S-1 governs:** if S-1 fires, the fold-2 and fold-3 work stops and is reported as compute only.
