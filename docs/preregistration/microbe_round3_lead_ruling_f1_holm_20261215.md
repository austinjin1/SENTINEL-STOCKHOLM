# M3 SENTINEL-Microbe, round 3: lead ruling on the NEON freeze review F-1 / G-1 (2026-12-15)

**Sources.**
- `reviews/microbe_neon_freeze_review_20261215.md` (PASS WITH FIXES): F-1 blocking, plus G-1, G-2, W-1/W-2 and R-1.
- `reviews/microbe_neon_f1_recheck_20261215.md` (PASS): F-1 and G-1 closed.

No NEON or England test label has been read, and no look has been claimed.

## Rulings

1. **F-1 is fixed in code (option a).** H-M3's Holm correction runs per reference ROLE (tier0, rf_genus, xgb_genus, fusion) and per unit over the 16 stamped (route × target) hypotheses. The B4 seed rule is keyed by role, the same way.
   - The fix is in NEON code pin `a8b9de129914`, which supersedes `52334f124db3` for NEON. England pin `028af755c1c1` is unchanged.
   - New scoring hashes: **NEON `20343b04c74f4d5505e43f753cdba3a73f499aa9cbe3825393de6e11d0e7b7f0`**, **England `6f2c66da393fbad8e8ce8999fa431dbe3dc916ab988a7efeb7b79500a7a5f68b`**. These supersede `0aa7c626…` and `201aa7d1…`.
   - The pass rule is every role passing on both units with a positive difference. That is the stamped intersection–union (protocol lines 23, 255, 258 and 346-349).
2. **G-1:** m is FIXED at 16 (H-M3) and 8 (H-GEO), for both Holm and B4. A hypothesis that is missing, untested or NaN enters at p = 1 (not rejected) and is recorded.
3. **The strongest-simple-baseline family** (`prefit_extra.py`, deviations-02, which gates `label_eligible` only) is handled as follows:
   - m is FIXED at 14 for H-M3 (log_tn's two hypotheses are descriptive) and at 8 for H-GEO.
   - A missing entry counts as not rejected.
   - If any entry is missing or NaN, `label_eligible` is recomputed from the logged `vs_strongest_simple_baseline` p-values under this fixed m. No label is re-read, and the record discloses the recomputation.
   - `prefit_extra.py` is not edited.
4. **Order before the freeze:**
   1. this stamp;
   2. a rebuilt candidate with the new hashes;
   3. a re-run of the rehearsal's scoring half on the saved predictions, all 6 scenarios;
   4. the full EDIT_HOLD raised again;
   5. the FREEZE, written by the lead with the corrected writer (W-1/W-2).
5. **After the rehearsal re-run,** M3 verifies and reports, from command output:
   - every `hm3_targets_passing` row has `holm.m == 16`;
   - `holm.roles` equals `hm3_roles(candidate)`;
   - every `vs` entry carries its role;
   - the GEO rows have m = 8.

   This closes the reviewer's end-to-end gap: no test shows grouping by role when one role holds different models across targets.
6. **Disclosure:** Holm per role followed by intersection–union is the stamped design. Its family-wise error can exceed α (it is bounded by 4α). This is stated beside any H-M3 or H-GEO label.
