# Round 3 reserved unseen blocks (lead, 2026-12-07)

This file continues the "Reserved unseen blocks" sections of `docs/plans/sota_campaign.md`. That file is read-only
from 2026-12-07, because its sha256 `3b2261fe…` is pinned by records. Every block below was reserved **before any
result on it existed**. It is never used to train or tune any model, by any workstream.

## M2 Test-L (reserved 2026-12-07, lead ruling part 2 E4)

**The block:**
- AquaCorr-Global **Landsat** (L5/L7/L8/L9) matchup rows at **test-role** US water bodies of orbit split v3, dated
  ≤ 2023-12-31.
- The exclusions of `docs/plans/round3/M2_round3_plan.md` §7.1 apply.
- Counts from keys only:
  - chl-a: 13,678 rows in 249 blocks;
  - Secchi: 30,154 rows in 230 blocks.

**Also excluded from every training set:** every AquaCorr **Sentinel-2** row of a test-role lake dated ≤ 2023-12-31.
These rows sit inside Test-S's reserved space even though they are not Test-S chip rows.

**Lock.** M2 locks the block in its round-3 amendment with a frozen id list and its sha256, before any fit. Label
values are read only inside the sealed look.

## WQP rows dated 2024-01-01 or later (lead ruling part 2 F2)

**Who may train on them:** no workstream trains or tunes on them until both of these looks are done:
- the M2 headline look;
- the M7 TF25 look.

**What M7 may do:** use them only to define TF25, under these conditions:
- labels are read only inside its sealed look;
- every M2 test-role water body is excluded;
- no Sentinel-2-input model is scored on them.

**Notification:** M2, M1 and M6 are told.
