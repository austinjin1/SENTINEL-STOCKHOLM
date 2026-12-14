# M2 SENTINEL-Orbit, round 3: lead rulings 08, the arch-v2 comparator review (2026-12-09)

**Source.** `reviews/orbit_r3_comparator_code_review_20261209.md` (sha `431fc007…`), verdict PASS WITH FIXES. These rulings are made before any comparator select, finalize or validation row exists.

**Correction of record.** The arch-v2 comparators were fitted on 2026-11-13 by `scripts/train/orbitv2_comparators.py` (`6570458c…`, git `3b195e0`), not under the round-3 pins.

| Item | Ruling |
|---|---|
| **O31 (F1)** | The joint MDN_B head uses a diagonal covariance per component, while the released 2022 MSI MDN uses a full covariance. **Disclosed as a deviation:** 18 of each target's 72 members are the diagonal joint variant. The 54 single-target members match the published form. Comparator code is not changed (O27). The M2S label text names the deviation. |
| **O32 (F2)** | M2 registers a pin row of `orbitv2_comparators.py`'s 47-file closure plus the 4 arm configs. Registering changes no file. The lead runs an external hash check against that pin immediately before select and before finalize. |
| **O33 (F3)** | O11's definition of "NTU-class" (the NTU family plus AquaCorr-unspecified) applies to R-18 as well. The M2S look code and the power script use NTU + unspecified for turbidity, the same as comparator selection. |
| **O34 (F4)** | After finalize, a correction row records the descriptive comparators' block and marks the base targets' season + location GBM as descriptive. |
| **O35 (F5)** | Select once and finalize once, at B = 2,000, after confirming that no `mdsa` row exists. There is no second finalize. |
| **O36 (F6)** | Before select: fix the 2 failing tests, and add tests that catch the 4 surviving mutations (in-sample R-11 chain, early stopping on fit rows, GBM fitted on validation rows, published read-out as a mean). Test files only; no comparator code changes. |

**Disclosures carried to the M2S record:**
- 23 of 96 Secchi GBM members hit a seed's 3,000-round cap;
- NDVI and the flags are clipped before the log in 6 log-input ring members.
