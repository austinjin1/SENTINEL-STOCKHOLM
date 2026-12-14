# M5 SENTINEL-Biota, round 3: clarification B13a, the tuned GBMs and the UK design's G5 (2026-12-08)

**Clarifies:** B13 point 2 (row `4d664e2ba7ab`). Decided before any candidate number exists.

**The question.** The stamped 03:57Z comparator line defines:
- `lgbm_full_tuned`: "Inner 3-fold CV grouped by the fold group: region (= EA agency_area) on the UK design … UK input sets: [community], coords, nocoords";
- `lgbm_full_tuned_2a`: "the context columns (coords or nocoords) …".

Are the coords and community versions also UK-design references, gating the UK candidate table and the F-Z kill rule?

**The ruling: reading (b).**
- The 03:57Z line defines the **UK-trained (F-Z) comparators** and how they are tuned when fitted on the UK design. "UK input sets" names the input sets of those UK-trained comparators, all of which predict French rows at F-Z.
- The stamped 11-11 line keeps the UK design's **own** LightGBM references to nocoords ("not revisited"). So the UK-design G5 list stands: the stamped reference set, the B1 members, and `lgbm_full_tuned__nocoords` and `lgbm_full_tuned_2a__nocoords`.
- **The French F-Z G5 must require all five tuned variants:** `lgbm_full_tuned` × {community, coords, nocoords} and `lgbm_full_tuned_2a` × {coords, nocoords}. Every F-Z confirmatory comparison is against the strongest comparator over the full French F-Z set. The reviewer confirms this in the addendum_18 re-check.

**Why this cannot inflate a claim.**
- The UK-design gate feeds only the C-FZ choice and the F-Z kill rule. The kill rule is a futility gate, and a smaller UK_SINGLES set can only let a candidate through to the look.
- At the look, the candidate faces every F-Z comparator on French rows.
