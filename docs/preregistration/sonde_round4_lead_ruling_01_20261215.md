# M1 SENTINEL-Sonde, round 4: lead ruling 01 on the plan review (2026-12-15)

**Source.** `reviews/sonde_round4_plan_review_20261215.md`, verdict PASS WITH FIXES. No G-0 number exists, and no confirmatory label value has been read. All of the items below are fixed before any G-0 number.

| Item | Ruling |
|---|---|
| **B1. Confirmatory block** | It is the **M1-H3 new-site block**, primary population 644, under its stamped rules: the exact-G counts row (registered before any fit), DO confirmatory only if G ≥ 53, the S1b and S-T sensitivities, and the M1-N one-look coupling. Pool sites × WY2024–25 is **NOT released**: it belongs to the original track. Test-role cells are not used. |
| **B2. Fresh folds** | G-0 is decided on **folds 2 + 3**, with the specification frozen under a code pin first. My earlier licence to use fold-2/3 outputs for diagnosis is **withdrawn**. M1 reports whether any fold-2 score has been read or computed since S-1. If one has, G-0 uses only the folds that have not been read, and the plan says so. |
| **B3. Stack weights** | Fit them by the stamped §8 cross-fit on OOF rows, with few parameters (per variable × lead-bin, simplex). They are not fitted on ES rows. |
| **B4. Rules** | Delete "3 seeds where the candidate has any": the GPU-LightGBM refits are the seeds. Add a per-arm configuration cap (sota_campaign rule 6). Register and report every G-0 outcome. |
| **B5. References** | Restore the full stamped set:<br>- GBM Q and LS;<br>- hourly persistence, diel persistence, hourly climatology;<br>- R-NH, LSTM-hourly, MF-LSTM, Padrón TFT, each with a compute line;<br>- the equal-weight average and the E2-H-B-analogue stack (§8).<br>The gate is the minimum over references of per-reference median skill, with the reference list written out in G-0 and G-1. |
| **B6. Literature** | Read the Zenodo 24892361 tables and decide on TimesFM-2.5 / TiRex / Moirai as 6–12 h references by fidelity and availability, before any G-0 number. Check Chronos-2's pretraining data for USGS water-quality series, and disclose what you find. |
| **B7. Compute** | Rebuild the budget including every reference, fold-2/3 GBM, the final refits and Chronos on the new sites. The round-4 cap is raised to **350 GPU-h**; above that, M1 returns to the lead. GBM forecasting runs on CPU only, with a forecast-only booster load and a zero-progress stop. Entry 24 is stamped or superseded before use. |
| **Reserved sites** | Every round-4 loader calls `assert_no_reserved`. |

**Next.**
1. The revised plan as `docs/preregistration/sonde_round4_amendment.md`, plus a code pin.
2. The reviewer's confirmation.
3. The lead stamp.
4. Only then G-0.
