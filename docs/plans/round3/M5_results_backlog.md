# M5 SENTINEL-Biota — RESULTS.md backlog (round-3 ruling A9)

**Drafted:** 2026-12-07 by the M5 workstream (AI-assisted), for the lead to merge into RESULTS.md.

**Rules followed.**
- Every number below is a registry value quoted with its row id.
- No derived number is added. Where a difference or a count would be new, the text says "pending a registered
  script" instead of giving it.
- Display name: SENTINEL-Biota (registry `bioassess`).

---

## Entry 1 — 2026-11-13: SENTINEL-Biota M5-X single test look (spent)

*Replaces the stale line "M5-X follow-on track PRE-REGISTERED (no result yet) … snapshot `ced6d0538314`".*

**The look.**
- Claim row `39b0d8c3b72c` (2026-11-12 01:22 EST); prediction seal `f766a1b72ab2` (141 sealed prediction hashes).
- Scored 2026-11-13 16:16 EST; 569 scoring rows in experiment `bioassess_x_test`.
- Freeze `docs/preregistration/bioassess_x_freeze.json`, sha256 `ab4967e2…`.
- Lead record row `755fd94b7bd6`.
- Pre-registration snapshots: `ced6d0538314`, superseded by `47130a305f69`, then by `1a0c7f4b8331`; amendments
  `99e2181f8bff`.

**Blocks.**
- **X-L:** NLA 2022, leave-one-ecoregion-out × cycle-out, 9 folds.
- **X-U:** EA England 2021–26 `pool_fit` samples, leave-one-area-out × time-out, 19 folds.
- Primary metric: within-region `r2_anomaly`. Holm over 12.

**Confirmatory table** (candidate minus per-target comparator; registered rows):

| Block | Target | Δ [95 % CI] | Holm p | Label | Row |
|---|---|---|---|---|---|
| X-L | conductivity | +0.1067 [+0.0573, +0.1670] | 0 | SOTA (M5-X, X-L, within-region) | `2dda2d46a18d` |
| X-L | chloride | +0.0714 [+0.0434, +0.1017] | 0 | SOTA | `aabb10e92726` |
| X-L | pH | +0.0525 [+0.0271, +0.0793] | 0 | SOTA | `b6b821110aaf` |
| X-L | TN | +0.0304 [+0.0130, +0.0483] | 0.003 | SOTA | `8489e3d2b454` |
| X-L | turbidity | +0.0291 [+0.0138, +0.0442] | 0 | Above, not robust | `351a77d4410a` |
| X-L | TP | +0.0197 [−0.0030, +0.0446] | 0.2916 | Inconclusive (underpowered) | `1a0c454d3bed` |
| X-U | chloride | +0.0616 [+0.0374, +0.0874] | 0 | SOTA (M5-X, X-U, within-region) | `9d8e98fa29b0` |
| X-U | NH4 | +0.0212 [+0.0108, +0.0315] | 0 | SOTA, **tolerance flag** (realised MDE within tolerance of 0.02) | `5794448dd2b4` |
| X-U | nitrate | +0.0260 [+0.0138, +0.0388] | 0 | Above, not robust | `222a5f5f336c` |
| X-U | conductivity | +0.0137 [−0.0005, +0.0287] | 0.2312 | Inconclusive (underpowered) | `938518145c42` |
| X-U | orthophosphate | +0.0086 [−0.0018, +0.0187] | 0.2916 | Competitive | `d7a178c7a610` |
| X-U | pH | −0.0043 [−0.0201, +0.0126] | 1 | Inconclusive (underpowered) | `4e68012cf38c` |

**Who carries the labels: ensembles.**
- X-L candidate: `ens_c_form` = mean(BioSet member, RF[community+geography], TabPFN v2).
- X-U candidate: `ens_top2` = mean(BioSet member, the two strongest development baselines).
- Wording: "BioSet adds signal to the strongest baselines", never "BioSet is SOTA" (review W2e).

**Matched baseline-only controls (round-3 rule A5 / X8).** For all six SOTA cells the candidate beats both rule
controls, every CI > 0:
- `cxr_nobioset` (leave-BioSet-out): `974e6cef2048`, `a0c18b804612`, `4fe7b54fab60`, `4cebb75e05eb`,
  `23d576f2e619`, `e417907d8853`;
- `cxr_swap` (equal-size swap): `b0c0627d0b01`, `63a69a7851b2`, `008138515e49`, `64bc7e4593de`, `4af6a36d4681`,
  `604696442115`.

**Against the strongest comparator on test (review W2e).** Each SOTA cell's weakest listed margin:

| Cell | Margin [95 % CI] | Against | Row |
|---|---|---|---|
| X-L conductivity | +0.0289 [+0.0104, +0.0475] | `bens_rfctx_tabpfn` | `f3546edafacd` |
| X-L chloride | +0.0259 [+0.0105, +0.0402] | `bens_rfctx_tabpfn` | `aa98d9d9c80e` |
| X-L pH | +0.0388 [+0.0146, +0.0651] | `bens_rfctx_tabpfn` | `de01aed1b0e5` |
| X-L TN | +0.0304 [+0.0130, +0.0483] | `bens_rfctx_tabpfn` | `113430d2e96d` |
| X-U chloride | +0.0268 [+0.0079, +0.0460] | `bens_rfg_gbm_tabpfn` | `8f505a82b61a` |
| X-U NH4 | +0.0177 [+0.0099, +0.0255] | `idx_rf_geo` | `8b9ee9e769d7` |

*A Holm sensitivity against the strongest-on-test comparator is pending a registered script; no number is given
here.*

**Non-label cells, in the registry's own words** (the lead record's wording is wrong here; see
`M5X_lead_record_corrections.md`):
- X-U pH has a negative point estimate and is **Inconclusive (underpowered)**. It beats none of 4 listed comparators,
  and none of them is significantly above it (`71152318149e`, `1322d211d79e`, `b3d25717c183`, `0b24e0243208`).
- X-L turbidity fails to beat `tabpfn_community` (`9aeac8d3802e`).
- X-U nitrate fails to beat `bens_rfg_gbm_tabpfn` (`226c86e1c265`).

**BioSet member alone (post hoc, descriptive, not a label).** Registered test `r2_anomaly`:

| X-U target | BioSet | Best non-SENTINEL comparator |
|---|---|---|
| chloride | 0.4130 (`16db2fc8e561`) | 0.3895 (`3345ce64bcc8`) |
| conductivity | 0.5127 (`9e7dcadc3748`) | 0.5073 (`387b36a99aad`) |
| NH4 | 0.2526 (`491b89e606a2`) | 0.2320 (`9e756a4f8b83`) |
| nitrate | 0.3732 (`c110dac3ef21`) | 0.3273 (`f94832cdc5b5`) |
| orthophosphate | 0.3252 (`ccaa6efe72c1`) | 0.3254 (`74169f1ee05e`) |
| pH | 0.2049 (`7b0a75234267`) | 0.1936 (`ccddf0b86525`) |

| X-L target | BioSet | Best non-SENTINEL comparator |
|---|---|---|
| chloride | 0.3185 (`4b4ac7603902`) | 0.3470 (`e5ec43da9ea3`) |
| conductivity | 0.4056 (`c40bac878702`) | 0.4443 (`4e194b81d833`) |
| TN | 0.3687 (`3c61ac2fde0d`) | 0.4027 (`a9c6f9765ece`) |
| TP | 0.4155 (`5c6798e40105`) | 0.4404 (`601f31b5d893`) |
| turbidity | 0.3598 (`1984e68bf285`) | 0.3801 (`26f8f9c7d054`) |
| pH | 0.3100 (`4b31e5cb6847`) | 0.2923 (`a8853dcbbe3f`) |

Paired CIs for these pairs are pending a registered post-hoc script. The review (W2e) counted 4 of 6 X-U targets.

**Caveats that travel with this result.**
- GJAM not compared (`2f8c42772699`): failed the pre-declared fidelity check.
- TRPI not compared (`37a2525e80d8`): no licensed taxon scores.
- TabPFN-2.5 and later releases were not compared (licence).
- Comparator row caps: RF / LightGBM / MEMLM were capped at 60,000 training rows, but **the cap never bound**. The
  largest labelled set in the whole M5-X design is 53,431 rows (`3404a8ce8330`, `17e4e2f40c2e`); the X-U "same"
  variants have 23,665–48,011 (`9cae0551629a` … `ab5948a31741`). TabPFN v2 used ≤ 6,000 context rows by design.
- BioSet trained one multi-target model on the 48,356 UK rows that carry any target (`64b3dc9940fc`).
- X-L loaded 973 of 974 test rows. 459 X-L test rows sit at Fuse/D2n test sites (input exposure, M5-X protocol
  amendment v11 item 4).

**Integrity checks.** The 2026-11-24 review recomputed `r2_anomaly` from the sealed predictions, and the frozen code
snapshot verifies. Live-tree `gpu.py` drift is infrastructure only; the lead's note is pending (round-3 ruling B, M5).

---

## Entry 2 — correction to the 2026-11-09 M5 Test B sentence (review W2f)

*Replace "Test B (cycle-out, same regions): C's gain ≈ 0 (all CIs include 0)" with:*

- **Test B** (cycle-out, same regions; secondary, unadjusted). C minus its comparator:
  - TP +0.0168 [+0.0092, +0.0246] (`03b5058718bb`) and turbidity +0.0139 [+0.0036, +0.0243] (`08da7f10434a`) **exclude
    0**.
  - Chloride −0.0006 (`2a79ddaca3ac`), conductivity +0.0011 (`adf2837d35c9`), TN −0.0032 (`a29d29a512f3`) and pH
    +0.0056 (`81ec9243014f`) include 0.
- **Against the leave-BioSet-out control:**
  - turbidity −0.0007 [−0.0068, +0.0056] (`dd3f813fe9ac`): the turbidity gain is an **ensembling effect**;
  - TP +0.0177 [+0.0102, +0.0256] (`bb654b571f21`).
- The geography-only RF sentence stands.

---

## Entry 3 — M5-F France block: records from 2026-11-10 to 2026-12-07 (no validation number exists)

- **2026-11-10:**
  - protocol v1 stamped, partial (`f87159c7dc1d`);
  - synthetic smoke rows (`c7a5e8584b68`, `675633a30893`);
  - biology pull started (`09ffb9f65ff0`);
  - #7 timing (`5494c22d5104`, `15436bf837bd`).
- **2026-11-12:** lead deviations D-1..D-5 (`1be86917490c`).
- **2026-11-14:** gate G2 (`d2a5980b16df`). Lock list of 31,584 operation keys; the counts are in that row.
- **2026-12-07:** step C (physico-chemistry) pull started under G2 (`4fb75d154d6f`; stations requested in that row).
  The G3 feasibility counts follow on completion (experiment `bioassess_f/g3_counts`; ids to add when written).

## Entry 4 — 2026-12-07: round-3 parity check K-GBM (post-hoc, descriptive; never a re-claim)

- A tuned LightGBM against the stored BioSet member, on the **spent M5-X development design** (no test row).
- Experiment `bioassess_round3/parity_kgbm`. Ids are added when the scoring rows exist.
- It is not a validation number on a round-3 arm.

## Entry 5 — provenance notes (review W3)

- Two M5 development rows were written by inline code and are pending re-derivation by a script with `supersedes`:
  `dc08e7e83e36`, `2f821dd3afc4`.
- Seven procedural rows carry no metric: `c81fa2743cb5`, `ced6d0538314`, `df5fb0f80959`, `09ffb9f65ff0`,
  `15436bf837bd`, `755fd94b7bd6`, `d2a5980b16df`.
