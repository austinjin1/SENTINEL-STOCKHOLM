# M2 SENTINEL-Orbit, round 3: lead determination, Test-L HOLD (2026-12-15)

**The registered binding MDE** (amendment §6.5, O41 Q5; run `690d216bc80f`; code pin `b5b32ef2f824`, stamp `cddc86c7667e`; record `binding_mde.json` sha `f0a6065f…`). The lead verified these rows in the registry:

| Target | Binding MDE80 | Binding comparator | Committed effect | Status |
|---|---|---|---|---|
| chl-a | 13.313 (`af5b09c90a37`) | gbm_pooled | 5.0 | **descriptive** |
| Secchi | 10.330 (`0653d1f0d8b5`) | rf_after_hanly2025 | 3.5 | **descriptive** |

Under A3 and D1, and the O41 Q6 label rule, no Test-L label is attainable on either endpoint, whatever the look shows.

**Context: Atlas leads every comparator on validation.** On the K2 cell, Atlas's units score chl-a MdSA 70.5–71.2 and Secchi 26.2–26.6. The best comparators score 85.5 (R-10) and 31.8 (R-10). The re-check rows are `930b446fd0e8` and `d3976c9d1dad` (O44) and the O42 re-exam. The gains are large on average but very uneven across water bodies, and §6.5's role-block SD_block makes the MDE exceed the committed effects.

## Determination

1. **`M2L/test` is HELD and is not spent this round.** No Test-L value has been or will be read. The following are all kept exactly as pinned and stamped:
   - the lock `aa6e349af192`;
   - the O39 draw and its pin `01a9ceafe8f3`;
   - the comparator bundle (`8a817e6b…`, 0444);
   - the D3 RFs;
   - the look code and its reviews;
   - every pin.
2. **No committed effect, estimand or A3 rule is changed.** The validation gains are known, so any such change now would be outcome-informed. The options note (`M2_round4_landsat_power_options_20261214.md`) found no powered route under the current rules.
3. **The round-4 Orbit model plan is PARKED on priority grounds.** The user has ruled Orbit done for this round; its result is the M2S chl-a state-of-the-art label, row `60baad57f53c`. The plan is not parked on impossibility: the independent review (`orbit_r4_model_plan_review_20261214.md`, M-1) showed that the draft's "oracle floor" is a proportional-gain reference, not a bound, so a powered Test-L after model work remains an open question.
4. **Any future use of Test-L** needs a new stamped amendment that leaves the committed effects as stamped, plus a fresh binding MDE on then-current models, computed before any Test-L read.
