# M2 SENTINEL-Orbit: the lead's determination of the claim labels for the v1 track U look `M2U/test` (2026-12-09)

**The look:**
- FREEZE `81ccfa2a…`;
- claim row `86faf7f0f89e`, 23:15:27Z;
- seal row `8b3b44ffb3d8`, 23:24:44Z;
- SCORED 2026-12-08T18:44:24 EST, 1,709 planned rows;
- skips row `f08ca6282627`, 4 skips;
- O19 water-body sensitivity: `orbit_TEST_dev_v5_trackU_wbsens`, 39 of 39 rows, all 12 role-block pairs reproduced.

The lead read the rows from `results/registry.jsonl`, and M2 confirmed them.

## The rule

Protocol §11.2 sets the track U endpoint (secondary) as "the same H1 comparison": chl-a vs MDN_B, GBM imagery + context and location kNN, all refitted on U-fit, ≥ 3 seeds, scored once after the freeze.

## Rows (chl-a, trackU_test:all, n 581, 68 role blocks; SENTINEL − comparator, MdSA points)

| Row | Comparator | Difference | 95 % CI | p | Seeds better |
|---|---|---|---|---|---|
| `9f8fa4b5bdd7` | MDN_B | −2.00 | [−8.46, 4.53] | 0.5 | 1/5 (`720314b0c58d`) |
| `cf3f00bbfd87` | GBM | −20.04 | [−29.63, −10.58] | 0.003 | 5/5 |
| `49e3af47c7a3` | kNN | −70.17 | [−140.17, −28.56] | 0.0 | 5/5 |

The water-body sensitivity agrees: against MDN_B, [−9.11, 4.09] and p 0.521.

## Determination

1. **The track U endpoint is NOT met.** The MDN_B CI includes 0, and only 1 of 5 networks beats MDN_B. The result is **"competitive"**.
2. **Secchi, TSS and turbidity are descriptive** under §11.2. For the record, Secchi's IUT p of 0.028 would not survive a ×3 Holm in any case (0.084).
3. **`mdn_official`** (the published MDN as released) is a descriptive comparator outside the endpoint. Its rows are chl-a −38.31 [−72.06, −17.43] and TSS −56.03 [−93.04, −18.95].

**Both v1 looks are now spent.** Neither earns a "State of the art" or "first-in-class" label:
- the main look is competitive on chl-a, with H2 met for Secchi depth (row `21ef60c17b74`);
- track U is competitive on chl-a.

Any further Orbit claim depends on v2: the §3.6 selection, the stamped round-3 looks, and Test-L, if Atlas passes K2.
