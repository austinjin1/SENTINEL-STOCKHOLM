# M7 SENTINEL-Lite, round 4: lead ruling 01 on the plan review (2026-12-15)

**Source.** `reviews/lite_round4_plan_review_20261215.md`, verdict PASS WITH FIXES. No FRESH-S label value has been read and no round-4 fit has run. Lock row `deb936ea7590` and audit row `b36f78f47166` are keys-only and are superseded below.

| Item | Ruling |
|---|---|
| **B1. C0** | **C0 = `r3dec_cf`**, the F4 winner recorded in FREEZE_lite_tf25.json. `r3dec_cf_mt` competes only under G3, like C1–C3. Choosing it because it was the best TF25 Secchi scorer would be selection on a spent test, so that is forbidden. |
| **B2. KD teacher overlap** | Drop the 95 FRESH-S water bodies (145 sites, 328 chips) that reach `teacher_targets_litesafe_national2`. Add that check to `r4.assert_disjoint` and to the audit, covering every label source any arm, teacher, anchor or comparator uses. Then re-lock. |
| **B3. Kind of test** | (a) **Dev analogue:** build one from the pm7 excluded lake-Secchi chips in val-only water bodies. Every round-4 gate, the selection and the realised-variance power check use it, alongside the national val.<br>(b) **2022–23 chips:** they stay IN the primary. That is the harder case, so it inflates nothing. Report a ≤ 2021 stratum as descriptive. |
| **B4. Power** | A3 stays as stamped. Before FRESH-S is spent, the binding MDE is recomputed from the realised paired variance on the dev analogue, maximised over every claim comparator. If it exceeds 3.5, FRESH-S is descriptive and gets no label. State the Holm family in the amendment. |
| **Test-N adjacency** | **EXCLUDE** the 202 units (432 chips) in national test blocks. Test-N stays pristine as an independent future test. |
| **Family** | S1–S4 and P1 are claim comparators in the FIC family, not "floor references". |
| **§6.2(a)** | YES. The anchor alone (val 35.623) is a G3 comparator. |
| **LAGOS-style comparator** | ADD a non-image comparator: location, season, lake morphometry, land cover. |
| **LAGOS-US LANDSAT** | Pre-declare the 485-unit HydroLAKES subset where Hanly 2025 applies, with the claim's scope on that subset. |
| **C0 eligibility** | Decided now: C0 must pass G3 like every candidate. The lead has no later discretion. |
| **Shared tile and date** | DROP the up to 65 chips that share a NAIP tile and date with labelled chips. |

**Next.**
1. A superseding keys-only lock and audit with B2, Test-N and tile fixes, a new MDE and label_values_read false.
2. The revised plan.
3. A short re-check by the reviewer.
4. A lead stamp of the round-4 amendment before any confirmatory use.

Dev screens may continue on train and val, but nothing is selected on FRESH-S.
