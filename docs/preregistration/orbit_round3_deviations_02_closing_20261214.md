# M2 SENTINEL-Orbit, round 3: deviations 02 and closing record (2026-12-14)

Written by M2 at the close of round 3, for the lead. It lists the outcome of every look, every lead ruling (O1–O45),
every incident and every disclosure that travels with an Orbit result. It introduces no new number: each value
cites its registry row or file.

## 1. Outcome of round 3

| Look / block | Status | Determination | Result |
|---|---|---|---|
| `M2/test` (v1, S2, 2024–25 unseen lakes) | spent 2026-12-08 | `21ef60c17b74` | chl-a competitive (H1 not met); Secchi H2 met; no SOTA label (backlog B-7) |
| `M2U/test` (v1 Track U) | spent 2026-12-08 | `19e31c7ed3a9` | not met; competitive (B-7) |
| `M2S/test` (v1, v2 = A0; S2 archive 2015–2023) | spent 2026-12-14 | `60baad57f53c` | **H1-S chl-a: "State of the art" for v1 and v2**; Secchi, TSS, turbidity descriptive (R-18) |
| `M2L/test` (Atlas, Landsat, 37,124 locked rows) | **HELD unread, not spent** | `223dae4d5f0f` (erratum `4e05185193d4`) | binding MDE descriptive on both endpoints; no Test-L value read |

The `M2S/test` result is reported only in the lead's wording (determination `60baad57f53c`), verbatim:

> "SENTINEL-Orbit (v1 and v2) is state of the art for chlorophyll-a retrieval from Sentinel-2 on unseen lakes, archive
> years 2015–2023, scenes shared with training: lower MdSA than the retrained MDN, the imagery + season/location GBM,
> location kNN and their MDN+GBM average, with every role-block CI excluding 0, Holm-adjusted p 0.008, and every
> frozen network individually better. This endpoint was pre-declared under-powered at the validation gain (R-18b).
> One confirmatory family, two hypotheses. Diagonal joint MDN head disclosed (O31); comparator validation rows
> registered after the arms' (O27)."

## 2. Test-L: why it is held, and what is kept

- **Binding MDE (§6.5, O41 Q5)** on the natural K2 Landsat validation cell, max over the O41 Q1 claim comparators.
  Scratch dry run (record `331a967c…`, reviewer recomputed exactly): chl-a 13.31 (gbm_pooled) > 5.0, Secchi 10.33
  (Hanly) > 3.5, so both DESCRIPTIVE. **Registered** (2026-12-14 21:36, `orbit_round3/m2l_binding_mde`, 18 rows,
  control `690d216bc80f`, record `sentinel_runs/orbit/v3/m2l_power/binding_mde.json` `f0a6065f…`, identical to the
  dry run): chl-a `af5b09c90a37` 13.3134 (gbm_pooled) > 5.0 and Secchi `0653d1f0d8b5` 10.3296 (Hanly) > 3.5:
  **both DESCRIPTIVE**.
- Under the O41 Q6 label rule ("the endpoint confirmatory by binding MDE"), no Test-L label is attainable. A
  descriptive-only look would spend the only Landsat test block. **Lead determination:**
  `orbit_round3_lead_determination_testL_hold_20261215.md` (sha `032c1cbd…`), row `223dae4d5f0f`: `M2L/test` is HELD
  and not spent this round; any future use needs a new stamped amendment that keeps the committed effects and a fresh
  binding MDE on then-current models before any Test-L read.
- **Erratum `4e05185193d4`:** the determination cited the Test-S lock stamp `aa6e349af192` by mistake; the Test-L
  lock is row `a30682101bb1`. Both are cited here; the lock kept by the hold is `a30682101bb1`.
- No effect, A3 rule or estimand changes (lead, 2026-12-14): raising effects or picking a new estimand after the
  validation gains are known would be outcome-informed.
- **Kept as is, unread:** the lock (`orbit_testL_ids_20261207.txt` `d0d6713c…`, record `39428960…`, row
  `a30682101bb1`); the O39 draw (csv `d40a6f80…`, record `682c3d9d…`, pin `01a9ceafe8f3`); the accepted comparator
  bundle `sentinel_runs/orbit/v3/comparators_L` (SHA256SUMS `8a817e6b…`, O45; files 0444, directories 0555); the D3
  fits (rows `6eb219a21bd3`, `15034a2dd04e`, `4faed9704ae1`); the look code (look review `0626dbbd…`, locked); every
  pin and stamp listed in §5.
- **Development evidence for later rounds** (no Test-L value read):
  - `docs/plans/round3/M2_round4_landsat_power_options_20261214.md` (`44b992ae…`, accepted by the lead): no powered
    confirmatory Landsat route exists (blocks needed ≈ 1,740 chl-a / 2,000 Secchi against 245 / 229 locked).
  - `docs/plans/round3/M2_round4_orbit_model_plan_draft_20261214.md` (`b3bd23cd…`): diagnosis of SD_block (a few
    heavy blocks carry most of it). **PARKED** by the lead on priority grounds only (Orbit is considered done; compute
    goes to the other models), not on impossibility; no GPU spend this round. Independent review
    `reviews/orbit_r4_model_plan_review_20261214.md` (`c0b64829…`): **PASS WITH CHANGES** (M-1…M-7, m-1…m-5), to be
    applied if the plan is ever unparked.
  - **Correction (review M-1):** the draft's "oracle floor" (a uniform *relative* gain: MDE80 ≈ 6.1 / 7.1 / 6.0) is
    a proportional-gain reference, not a bound. A uniform log-additive gain gives ≈ 2.5 / 3.0 / 1.7, and a uniform
    gain in MdSA points gives 0. Whether round-4 model work could make a Landsat test confirmatory is therefore
    **open**, not shown impossible. The Test-L hold rests on the binding MDE of the current models, not on this.

## 3. Lead rulings of round 3

| Ruling | File | Subject |
|---|---|---|
| O1–O9 | `orbit_round3_lead_rulings.md` | Test-L family {chl-a, Secchi}, Holm 2, A3 per cell; Test-S pseudo-replicate guard; build gate; D3 approved; SceneRef gate; routes; order of work; shared code 0444; `wqp_v2` |
| O10–O13 | `_02.md` | `load_wqp_v2` merges identical values only; "NTU-class"; USGS RSR tables; view A off at inference |
| O14–O15 | `_03.md` | AquaCorr `rrs_*` are ρ (no π); corrupt reflectance values |
| O16–O21 | `_04.md`, `_04a.md` | events E4a descriptive; secondary cells and H3 not evaluated; O19 water-body sensitivity by a script hashed before the claim; per-seed rule with missing networks; N-2/N-3 |
| O22–O23 | `_05.md` | SceneRef out of M2S; new scoring script for Atlas selection and K2 |
| O24–O26 | `_06.md` | Landsat member selection; K2 comparators; K2 natural row-weighted estimand |
| O27–O30 | `_07.md` | R-14a [REF-ORDER] breach accepted as a deviation; units.py provenance; pin stamps; F1–F8 |
| O31–O36 | `_08.md` | diagonal joint MDN head disclosed; comparator closure pin; NTU-class in R-18; descriptive-comparator correction row; select/finalize once at B 2,000; test fixes before select |
| O37–O38 | `_09_pin_stamps.md` | U-1 Atlas geometry input; stamps of the round-3 code pins |
| O39 | `orbit_round3_lead_ruling_o39_testL_draw_20261214.md` | the §6.4 draw executed late (after the Atlas and comparator fits, before any Test-L number), keys only |
| O40 | `…_o40_d3_recipes_20261214.md` | D3 re-implementations after Hanly 2025 and Rubin 2021, with deviation lists |
| O41 | `…_o41_m2l_design_20261214.md` | M2L design Q1–Q13 (claim sets, history members, binding MDE, label rule, stamp set) |
| O42 | `…_o42_wqp_v2_verification_20261214.md` | wqp_v2 V-1/V-2 accepted and disclosed; touched-row sensitivity; V-3 null-date guard |
| O43 | `…_o43_d3_readings_20261214.md` | D3 readings; the protected-row read not acceptable; "nothing beyond keys written" |
| O44 | `…_o44_gbm_hist_refit_20261214.md` | chl-a gbm_hist replaced by the deterministic single-thread refit; K2 re-checked |
| O45 | `…_o45_bundle_acceptance_20261214.md` (row `3ad07af16478`) | comparator bundle accepted on prediction identity; the SHA256SUMS-equality condition was mis-specified |

## 4. Incidents and deviations of round 3

| Id | When | What | Effect / resolution |
|---|---|---|---|
| D-1, D-2 | 2026-12-08 | FREEZE of `c0606d7` superseded before any claim (per-seed scoring missing); one regeneration (`orbit_round3_deviations_01.md`) | no look claimed under it |
| O27 | 2026-12-09 | comparator validation rows registered after the arms' (R-14a) | accepted with conditions; disclosed |
| O39 | 2026-12-14 | §6.4 draw executed after the fits | disclosed beside every Test-L result |
| O44 | 2026-12-14 | LightGBM l2 at 6 threads not bit-reproducible; chl-a gbm_hist refitted deterministically | rows `930b446fd0e8`, `d3976c9d1dad` equal K2's values to every digit; K2 re-check and O42 re-exam PASSED (record `8aa73bcc…`) |
| STOP / O45 | 2026-12-14 15:12 | the bundle `--write` SHA256SUMS ≠ dry3's (manifest run metadata only) | STOP reported; finalize showed 24/24 prediction shas and `val_preds.npz` byte-identical; accepted by O45 |
| I-1 | 2026-12-14 13:16 | a guard mutant of the binding-MDE tests wrote a synthetic stub `sentinel_runs/orbit/v3/m2l_power/binding_mde.json` | removed; registry untouched (lead verified); every M2L test file now redirects all output roots and the registry to tmp (draw `48ef4725`, comparators `d463e3a6` stamped `1967bad58f98`, O44 driver, power) |
| I-2 | 2026-12-14 ~19:44 | in-place mutation attempt on the pinned, stamped O44 driver | blocked by 0444, no change; earlier in-place harnesses (O44 driver before its pin; power script, unpinned) restored byte-identical; rule: mutation testing only in a scratch copy of the tree |
| plan-record | 2026-12-14 | the O44 `--plan` pre-run record names driver `95564f1a` although `c0b560cf` executed (the driver hashes its file at compute time) | scratch only; values identical to the registered record |

## 5. Pins, stamps and registered rows of the Test-L preparation (2026-12-14)

| Object | Pin row | Lead stamp |
|---|---|---|
| Test-L draw | `01a9ceafe8f3` | (O39) |
| D3 code | `eb2d16bb5a1f` | `3933f7dfe43f` |
| D3 Test-free copy | `434c7a51058c` | — |
| M2L comparator code | `592a91580e16` | `79fd5fea4b0b` |
| Comparator bundle | — | O45 `3ad07af16478` |
| Comparator test isolation | — | `1967bad58f98` |
| O44 driver | `ff282528bab0` | `9eb4e592c2cd` |
| Binding-MDE script (`a4b91b3a…`; review `9170cf01…` PASS after F-1) | `b5b32ef2f824` | `cddc86c7667e` |

## 6. Disclosures that travel with any Orbit round-3 result

- M2S: O27; O31; Secchi GBM round cap; clipped NDVI; U-1; units.py provenance; events omitted (O16); MDN_B interval
  comparison dropped; E7 omitted; the censored-row P(y ≤ DL) reading; the binding-count rule; testrows rulings
  1–10; time ordering (backlog, "M2S record").
- M2L (should a Test-L look ever run): O39 draw timing; O40 deviation lists ("re-implemented after <paper>"); O42;
  O43; O44 (verbatim disclosure in the bundle manifest); O45; the history disclosure (O41 Q3, verbatim in the look
  code); U-1; O14/O15; O24/O26; Atlas reaches Test-L only through K2.

## 7. Open items handed back

- Notes N-1/N-2 of the binding-MDE review (a synthetic test of `k2_crosscheck`; two defence-in-depth guards): tests
  only, after the run.
- The comparator test fixture's docstring names a registry check its code does not make (harmless; left so the
  stamped sha stands).
- No M2 GPU is held.
