# M7 SENTINEL-Lite, round 4: lead ruling 02 on the plan re-check (2026-12-15)

**Source.** `reviews/lite_round4_plan_recheck_20261215.md`, verdict PASS WITH FIXES. No FRESH-S label value has been read, and no round-4 confirmatory number exists.

| Item | Ruling |
|---|---|
| **z for B4** | **1.960 for all 21 comparators.** The stamped reject rule (`evaluate.py:172-182`, `holm_with_ci`) requires Holm AND a two-sided 95% CI that excludes 0 (`tf25_stats.py`; entry 23 l.232). So every comparison, including the IUT components, is a one-sided 0.025 test. MDE_c = (1.960 + 0.842)·SE_c. The Holm-2 over {S5, P3b} keeps its stamped form. This supersedes the 1.645 in rev. 1 §6.1, §10 and §11. |
| **test_time_n** | Test-N's pristine status COVERS test_time_n. Issue **lock 03**, which excludes the 24 water bodies (43 chips) sharing 25-km blocks with test_time_n chips. Record the new stamped-rule MDE; it is expected near 3.48. |
| **VAL-PM7** | (i) Keep only pm7_new chips (853), filtering on source2.<br>(ii) Match chips per unit to FRESH-S (2.00) before the √(units) scaling in B4.<br>(iii) Disclose the 553 chips at sites with selection-used val chips. Report the 341-chip subset at sites without val chips beside the main figure.<br>(iv) Drop the 9 VAL-PM7 chips that share a tile and date with FRESH-S. FRESH-S itself stays as locked.<br>(v) Add VAL-PM7 to assert_sources_clean. |
| **S12** | Freeze its feature list and the morphometry-only fallback in the amendment before any S12 fit. |
| **LAGOS subset** | 390 chips / 187 water bodies (post-B2). State that ruling 01's 485 was the pre-B2 count. Restore the caveat that the LAGOS-US model may have trained on these WQP rows. |
| **Pin** | Code pin 02 lists dev_valpm7 (the corrected file) and lock 03. |

**Next.**
1. Lock 03 and audit 03 (keys only).
2. Corrected VAL-PM7.
3. Pin 02.
4. The round-4 amendment file, `docs/preregistration/lite_round4_amendment.md`, which carries the plan as corrected.
5. The reviewer's confirmation.
6. The lead stamp.
