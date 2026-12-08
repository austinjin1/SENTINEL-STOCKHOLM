# M3 SENTINEL-Microbe — RESULTS.md backlog (rule A9; draft for the lead to merge)

**Drafted:** 2026-12-07, by M3. **Rule:** registry ids only; no new numbers. Each number below is either a value of
the cited registry row, or a value already recorded in the execution log `docs/preregistration/microbe_arch_v2_log.md`
(entry cited) and computed there from the cited rows.

Registry filters used: workstream `M3-microbe` (and `microbe` for lead rows `3df99e7999f8` and `ea81ee3cefbb`), parsed
`experiment` field, superseded rows dropped. Split `neon_dev/lodo_cv` = development leave-one-domain-out (LODO).

---

## Entry 1 — Status (replaces "PENDING")

**SENTINEL-Microbe (M3): no test look, no label.**
- No row of `M3/test`, `M3/test_b`, `M3E/test` or `microbe_ea_test` exists.
- Every number below is a **development** number and is **selection-biased**: about 45 configurations were run on the
  primary family.

## Entry 2 — Development record before architecture round v2 (phase 1, cycles 1–6)

| Item | Registry rows | Record |
|---|---|---|
| Phase-1 selection rows (SeqSet ×3, SeqEmb ×2) | `7e4d54d02d82`, `0eb3a69fc249`, `247e0facf67c`, `d2b34d4030b6`, `0482ff04daf9` | protocol §10.2 |
| Ens[V4-Ridge + V4-XGB] (cycle 3), the best development table | `5a2808f99cf4`..`86f58916b618` (8 r2 rows) | protocol §10.3; log E35 (mean 0.3250) |
| V4-XGB (cycle 3) | `38c9722e117b`..`a365bc998974` | log E35 (0.3143) |
| Matched baseline-only ensemble Ens[Ridge + XGB] on genus | `63a25aa4e4f6`..`0368241014c6` | log E35 (0.3072) |
| XGB[genus-CLR] untuned / tuned (W6) | `a6318f3d0a0d`.. / `04258577f7bf`..`4d6b4034cec7` | tuning lowered the score (amendment §1.1) |
| RF[genus-CLR] tuned (W6) | `5792212aac73`..`331134b3813d` | — |
| Cycle 5: SeqSet[kmer V4] on `lodo` / `lodo_x001` | `a0a87727e011`..`bac6a60f344a` / `88faa22438c6`..`78fcab7c26c7` | negative (amendment §1.1) |
| Cycle 6: EMP-pretrained SeqSet (#4) vs control (#3) | `1a4962b35e23`..`e76c432bd454` vs `8888c2c0336c`..`57f978128a82`; pretraining row `ac5f84fa3630` | **negative**. #5 not run (rule) and MiCoDa not fetched (amendment §1.1). |
| Controls: permutation nulls; site-identity probe | experiment `microbe_phase1_controls` (54 rows, 2026-10-25 → 11-10) | handoff §State |
| Cross-release (V4V5 → V3V4), SC | V4-XGB `da6407251f37`; Ridge[genus] `90a528aaaaf8`; XGB[genus] `3e1d2b5b7768`; RF[genus] `ad9efb3ef15d` | SC transfers |
| Cross-release (V4V5 → V3V4), TP: the level shift | V4-XGB `1d3d955f8f70`; XGB[genus] `a57a783df353` | TP fails for every model |

## Entry 3 — Architecture round v2: D1 NicheInvert-S, gate FAILED (clean negative)

- **Gate row**, evaluated once by the lead: **`0dd1bce4203f`**, re-issued format-only as **`f24d408cb4fe`** (same
  values; `extra.d1_gate` = "fail").
  - Condition 1: mean development-LODO R² 0.1857 against 0.294.
  - Condition 2: 0 of 8 targets at ≥ +0.03 over the strongest simple baseline; every delta negative.
- **D1 rows:**
  - NicheInvert-S P `b231341e010e`..`2c1806697bc9`; G `1d53da190d35`..`f54e5375e14f`.
  - A0 P `5b5f1b540c4b`..`32104fc23528`.
  - A1 P `1fc689b730ca`..`dbac4f5d7ae7`.
  - Attribution control `xgb_nichez_context` P `907cd3503cc5`..`404e06b84525`.
- **Mechanism** (log E35): variance collapse onto the context prior. The calibration file is
  `cv_archv2/lodo/P/niche_s_calibration.json`. The solver is not the cause.
- **Provenance caveat** (review 2026-11-24, W2): the gate row was written from stdin. A saved recompute script is
  provided for the lead's provenance row.

## Entry 4 — Architecture round v2: other arms and the parity list

**Arms:**
- **D3a V4-MR `xgb_v4mr` (slot #7):** P `b9c28a260a35`..`47e7b042dcd7`, G `db059d3f98eb`..`076e4f318d04`. It equals
  its cap twin `xgb_v4clr_3000` (P `df945072caaf`..`7f3c91ec8c71`; G `a45df1a4c988`..`13b3f352cf01`): a cap effect
  (log E33, E37).
- **Slot #8 (D3b `xgb_v4mr_stack`): NOT RUN.**
  - Projected 98–107 CPU-h for family P against 12 stamped (log E31–E33; lead decision of 2026-11-13). There is no
    registry row.
  - Twin `xgb_clr_stack`: P `05cc0ff25881`..`50c74c55866b`, G `edf72d99cf50`..`d152dc9e9e57`.
- **D2 NicheGeo-Phys: NOT RUN** (gate `f24d408cb4fe`).
- **D4 qPCR:** confound check `aebe3c13e662`..`01ea6ca3de74` (16 rows). The +QMP twins (G10) were not run (OQ12; lead
  ruling 2026-12-07).

**Parity list, family P:**
- RF[V4-CLR] `5330a1998cee`..`a65ee4c35d6f`;
- TabPFNv2[V4-CLR] `5cf52cbbac97`..`dea56a307e16`;
- WA-tol `41788011f885`..`a9539e36acb2`;
- WA-PLS `de19a374e99a`..`05bbe215af0f`;
- multi-output XGB `fed01f832cf3`..`4e6ce40a304d`;
- XGB[genus + family + order] `4ae6b2828848`..`8dd8928df9e6`.

**Saturation record** (log E35 for P, E37 and E39 for G): the leading models of five families lie inside the
bootstrap noise of one another, and `r2_region_median` is negative for every model on both families. **Every pooled
figure is reported with its within-group version** (campaign rule of 2026-11-14).

## Entry 5 — GEO-8 family (H-GEO): status

- **Development table:** 28 models with all 8 targets (log E39). The selectable entries are:
  - G1 `niche_s` (`1d53da190d35`..);
  - **G3 `xgb_v4mr` (`db059d3f98eb`..), the M\*_GEO of the freeze candidate**;
  - G7 `xgb_v4clr` (`a19dd9a3a2ce`..`b06dcbfcd35f`);
  - G8 `xgb_v4clr_context`;
  - G9 Ens[V4-Ridge + V4-XGB] (`318fec174d82`..`7f6f50f4cbf5`).
- **Not run:** G2, G4, G6 (ruling A3); G5 (slot #8 not run); G10 (OQ12).
- **Best development model is a comparator** on pH (WA-PLS `0a6e710ff964`) and DIC (WA-PLS `a545975fd98b`). A
  SOTA label on those targets is barred (amendment §7.5). Log E39/E40 named V4-XGB [cap 3,000] there; the correction
  is owed to the log.
- **Comparator `xgb_clr_tuned`, family G:** stopped by its job bound on 2026-11-14 (log E45).
  - Fold 18 was rerun under a re-derived 78-min bound: 46.7 min, rc 0.
  - It was merged once on 2026-12-07 (log E46). r2 rows: `6f7386e43632`, `b0cf60448878`, `9262cb030437`,
    `230cc2c89bdd`, `001d97c6e614`, `9b43c3945acd`, `4fcf7cf655d4`, `bc4a6e3b37dd`.
  - The family-G parity list is now complete.
- **GEO power file** `docs/preregistration/microbe_geo_power.json` (sha256 `b5d321c1…caf6`): written once.
  - Rows `6421086c106d` … `dce4d492dbad` (24 rows, experiment `microbe_arch_v2_geo_power`).
  - **All 8 GEO targets are underpowered on the 2024 holdout** (holdout-scaled MDD > 0.30; log E46). They stay in the
    family.
- `rf_clr_tuned` G `9a46330a5798`..`1e58777d2a33`.
- **GEO is scored in `M3/test` with H-M3.** It is descriptive if a required comparator is unfinished at the freeze
  (amendment §7.7).

## Entry 6 — England tracks

- **H3** (NEON → England transfer, evaluation-only): stamped, row `3df99e7999f8`. "H3 tests whether the NEON
  ceiling is portable to a second national network; it adds no development rows and cannot move the development
  ceiling."
- **Deviations file 03:** the lead's rulings file says it is stamped, but **no stamp row exists yet** (lead action).
- **H4: NOT RUN.** The label file has no site or date key (dev02 lead rulings §2).
- **No England label has been downloaded.**

## Entry 7 — Process records and disclosures

| Record | Registry row |
|---|---|
| A test wrote a stub into the real runs root; the lead removed it | `7ff269f78b5a` (log E43) |
| A stamped file (dev02) was edited and reverted byte-for-byte | log E44; the release was restored on `3df99e7999f8` |
| Hash-conflict resolution for the GEO power script | `ea81ee3cefbb` |
| Workstream-field pointer | `ddf394788d3a` |
| Exposure I-04: censored-flag and value-present counts of the holdout and reserve | arch-v2 lead rulings I-04 |
| Exposure E4: the England GitHub table streamed once, no value kept | log E4 |

## Entry 8 — Not run, with reasons (M3 architecture round v2)

| Arm | Reason |
|---|---|
| D2 | Gate failed (`f24d408cb4fe`) |
| D3b / slot #8 | Unaffordable: 98–107 CPU-h against 12 stamped (log E33) |
| G5 | Slot #8 not run |
| G2, G4, G6 | Ruling A3 (cap of 8) |
| G10, D4 +QMP, `niche_s_qmp` | OQ12; no new arm joins the NEON look |
| H4 | No site or date key |
| GAS-3 | Download not authorised (L5); Test-B only (B11) |
| Cycle-6 #5; MiCoDa | Rule: #4 < #3 |
