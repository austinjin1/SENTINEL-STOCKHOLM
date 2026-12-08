# M3 SENTINEL-Microbe: round-3 plan (phase 1: plan review and proposal)

**Date:** 2026-12-07. **Author:** M3 (code key `microbe`). **Status:** proposal for the lead's rulings.

**What was done to write it.** Nothing in this file has been run:
- no model was fitted, and no validation metric was computed on any arm;
- no label of a reserved or unseen block was read;
- no registry row was written, nothing was downloaded, and no existing file was edited.

This file is the only file written.

**Sources read.**
- `docs/plans/round3/ROUND3_BRIEF.md`.
- `docs/plans/architecture_research/M3_architecture_plan.md`.
- The M3 parts of `LEAD_DECISIONS_20261110.md`: lines 51–61, part 4 (stamp), part 6 (V4-MR ruling), part 17 (D1 gate) and part 28 (H3 stamp).
- The M3 parts of `SYNTHESIS.md`: §0, §3.4 and §5.1.
- `docs/handoff/M3-microbe.md`.
- The stamped amendment and its rulings, the V4-MR ruling, deviations files 01–03 with their rulings, and the execution log E1–E44.
- `microbe_protocol.md` §1, §2.3, §8, §10 (C1, §10.5, §10.7, §10.8) and `microbe_ea_protocol.md`.
- `docs/novelty_checks/microbe.md`.
- `sentinel/models/microbe/` (`testlook_ea.py`, `testlook.py`, `stamp.py`, `seqset.py`, `dna.py`, `splits.py`).
- `scripts/eval/microbe_final.py`.
- `REVIEW_REPORT_CODEBASE_2026-11-24.md` and `docs/plans/sota_campaign.md`.
- The registry: 92,109 rows, of which 5,510 are M3 rows; the last M3 row is at 2026-11-14T08:42:41Z.
- The lane status files under `sentinel_runs/microbe/logs/`.

**Inventory scripts.** These were read-only scratch scripts outside the repository and are not part of the record. They covered:
- registry row ids and the existing development tables;
- EMP metadata non-null counts;
- counts-only power arithmetic.

None of them opened a protected, reserved or unseen label.

---

## 0. Summary

- **Status.** M3 has had no test look and holds no label.
  - Round v2 closed on development with a clean architectural negative: D1 NicheInvert-S failed its gate on both
    conditions (`0dd1bce4203f`, re-issued as `f24d408cb4fe`).
  - The task is measured to be saturated: the top ten of 45 configurations sit within 0.022 R², and the
    within-region R² is negative for every model on both target families.
  - Slot #8 was not run (98–107 CPU-h against 12 stamped).
  - The freeze candidate was due on 2026-11-30 and was not sent.
  - One required comparator run was stopped by its bound on 2026-11-14 and has not been reported.
- **Plain answer: M3 is unlikely to earn a label in round 3.**
  - P(at least one scoped label by 2027-02-28) ≈ 0.08 (0.05–0.12). Almost all of it comes from the England
    transfer look (H3), which is already stamped. I propose three comparator tightenings for that look (§6.1,
    §7), and they lower this figure on purpose.
  - P(a label for a *new* architecture) ≈ 0.03.
  - The binding limit is the number of independent sites in every test block, not model capacity. NEON has 33
    sites; England has 22 letter groups. The minimum detectable paired difference is 0.27–0.51 R² on the NEON
    holdout and 0.09–0.23 in Spearman ρ on England. The gaps between models are ≤ 0.02–0.05.
- **Best honest outcome.**
  1. Round v2 reported in RESULTS.md as a measured negative, with its mechanism.
  2. The frozen NEON look scored once, with "not separable at this power" stated wherever it applies.
  3. The first NEON → England transfer result for 16S → water chemistry (9 determinands), stated with its power
     limit.
  4. One cheap, falsifiable test of the only claim sequence-aware models can still make (that they transfer
     better than tables), run at the only block where it can matter and gated label-free before any label
     exists.
  5. A released benchmark: splits, unit tables, baselines and power files.
- **Top proposal: R3-A "SeqShare-X"** (§6.1). It is a bounded, sequence-shared residual on the strongest table
  model, for out-of-vocabulary units at cross-network transfer, scored in the stamped single look `M3E/test`.
  - Two label-free go/no-go gates come first, then a development gate on NEON.
  - Cost: ≤ 2 GPU-h and about 30 CPU-h.
  - P(label) ≈ 0.02–0.03.
- **R3-B** (more networks, with parity) is a conditional go. No open dataset of ≥ 300 sites with same-visit
  chemistry exists to give M3 a stronger test block (§4.2). **R3-C** (a region-invariant encoder) is a no-go.
- **First in phase 2:** the eleven open items of §3.
  - Six block the NEON freeze: items 1, 3, 4, 5, 6 and 11.
  - Two more block the England look: items 2 and 8.
  - Items 1–3 need a lead ruling before anything else.

---

## 1. Where the model stands

### 1.1 Test looks and labels so far

None. The registry, filtered on parsed fields on 2026-12-07, holds 0 rows of the following:
- experiment `M3/test`, `M3/test_b`, `microbe_test`, `microbe_test_b`, `M3E/test` or `microbe_ea_test`;
- any split starting `M3/test`, `M3E/` or `ea_england`.

No SOTA, first-in-class or competitive label exists. There is no `FREEZE_microbe.json`, no
`FREEZE_microbe_ea.json`, no freeze candidate, no `microbe_ea_ids.json` and no `microbe_geo_power.json`. The
2026-11-24 review states the same: "No M3 test or holdout row exists".

### 1.2 Best development numbers on the live tracks, against the bar

All numbers are development leave-one-domain-out (`neon_dev/lodo_cv`): pooled R², mean over 8 targets, seeds 0–2
where stochastic, superseded rows dropped. They are **selection-biased**: about 45 configurations were run on
family P.

**Family P (H-M3: TN, TP, DOC, NO3, SC, turbidity, DO, chl-a)**

| Model | Mean R² | r2_anomaly | r2_region_median | Registry r2 rows (first..last) |
|---|---|---|---|---|
| Ens[V4-Ridge + V4-XGB] (expected M\*) | **0.3250** | 0.218 | −0.37 | `5a2808f99cf4`..`86f58916b618` |
| V4-XGB [cap 3,000] (comparator) | 0.3188 | 0.207 | −0.40 | `df945072caaf`..`7f3c91ec8c71` |
| V4-MR `xgb_v4mr` (slot #7; not eligible as M\*, B12) | 0.3186 | 0.210 | −0.45 | `b9c28a260a35`..`47e7b042dcd7` |
| V4-XGB + DOY + location | 0.3171 | 0.196 | −0.44 | phase-1 rows |
| V4-XGB | 0.3143 | 0.188 | −0.50 | `38c9722e117b`..`a365bc998974` |
| Ens[Ridge + XGB] on genus (matched baseline-only ensemble) | 0.3072 | 0.202 | −0.43 | `63a25aa4e4f6`..`0368241014c6` |
| TabPFNv2[V4-CLR] | 0.3050 | 0.179 | −0.49 | `5cf52cbbac97`..`dea56a307e16` |
| XGB[genus-CLR], untuned / tuned | 0.2893 / 0.2824 | 0.175 / 0.163 | −0.54 / −0.52 | `a6318f3d0a0d`.. / `04258577f7bf`.. |
| WA-PLS[V4] (published family) | 0.2813 | 0.182 | −0.36 | `de19a374e99a`..`05bbe215af0f` |
| SeqSet[kmer V4] (cycle 5) | 0.2690 | 0.135 | −0.57 | `a0a87727e011`..`bac6a60f344a` |
| NicheInvert-S (slot #6) | 0.1857 | 0.093 | −0.64 | `b231341e010e`..`2c1806697bc9` |

**Against the bar.**
- §15.1 analogue. Another registered model scores higher than the expected M\* on **7 of 8** targets: Δ −0.025
  (SC) to −0.083 (DO). The one exception is TP, at +0.009.
  - On at least 5 of those 7 targets the higher model is an amendment-§6 comparator, which makes it the
    strongest simple baseline as §6 defines it: DO (XGB[genus + context]), chl-a (V4-XGB + context), DOC
    (TabPFNv2[V4-CLR]), SC (V4-XGB cap 3,000) and turbidity (WA-PLS).
  - The per-target maximum is selection-biased upwards.
- H-M3 analogue (beat `tier0_best` and RF[genus-CLR], both bootstrap units, Holm). The 2026-11-10 plan found
  **1 target (SC)**; I have not recomputed it. The bar needs 2.
- D1 gate: **failed** (`f24d408cb4fe`).

**Family G (H-GEO: pH, Cl, SO4, Ca, DIC, DO % saturation, NH4, UV254)**

| Model | Mean R² | r2_region_median | Rows |
|---|---|---|---|
| V4-MR (G3, expected M\*_GEO) | **0.3758** | −0.38 | `db059d3f98eb`..`076e4f318d04` |
| V4-XGB [cap 3,000] (comparator) | 0.3704 | −0.36 | `a45df1a4c988`..`13b3f352cf01` |
| Ens[Ridge + XGB] genus (comparator) | 0.3668 | −0.43 | `9d65671c0c56`..`08c57bd3637a` |
| XGB[genus-CLR]-Stack (B5 twin) | 0.3572 | −0.35 | `edf72d99cf50`..`d152dc9e9e57` |
| Ens[V4-Ridge + V4-XGB] (G9) | 0.3545 | −0.35 | `318fec174d82`..`7f6f50f4cbf5` |
| V4-XGB (G7) / V4-XGB + context (G8) | 0.3463 / 0.3419 | −0.38 / −0.29 | `a19dd9a3a2ce`.. / phase rows |
| WA-PLS[V4] (published family) | 0.3379 | −0.35 | `0a6e710ff964`..`ef248922d97d` |
| RF[genus-CLR]-tuned | 0.3152 | −0.62 | `9a46330a5798`..`1e58777d2a33` |
| NicheInvert-S (G1) | 0.1989 | −0.77 | `1d53da190d35`..`f54e5375e14f` |
| `tier0_best` | −0.0353 | −1.27 | `75c6ab669259`..`1ed4e50eb001` |

The expected M\*_GEO is beaten per target on **8 of 8** targets by some registered model. The margins run from
−0.015 (Cl) to −0.116 (pH).

**A correction to log E39/E40.** Those entries name V4-XGB [cap 3,000] as the best development model on pH
(0.60) and DIC (0.855). The best model on both is in fact **WA-PLS**:
- pH 0.6786, row `0a6e710ff964`;
- DIC 0.8706, row `a545975fd98b`.

The conclusion is unchanged: the best model on both targets is a comparator, which bars a SOTA label there. The
log line owes an append-only correction (§3, item 10).

**Cross-release (development, V4V5 → V3V4; the second route of the 16-hypothesis H-M3 family).**
- Every model has a negative or near-zero R² on 7 of 8 targets: the level shift. For example, TP for V4-XGB is
  −1.488 (`1d3d955f8f70`).
- SC transfers, with n = 155:

  | Model | SC R² | Row |
  |---|---|---|
  | V4-XGB | 0.479 | `da6407251f37` |
  | V4-Ridge | 0.342 | `11d020efcbff` |
  | Ridge[genus] | 0.323 | `90a528aaaaf8` |
  | RF[genus] | 0.223 | `ad9efb3ef15d` |
  | XGB[genus] | 0.142 | `3e1d2b5b7768` |

- In the reverse direction (V3V4 → V4V5), V4-XGB drops to 0.21 on SC while V4-Ridge holds 0.54. The advantage
  of the representation therefore does not hold in both directions.

**England (H3) and the event track.** Neither has a development number by design:
- H3 is evaluation-only.
- The event development run (`events_microbe.py`) was owed before the freeze candidate and has **no** registry
  row.

### 1.3 Spent blocks

**None.** M3 has spent no test block. Two partial exposures are disclosed and on record:
- **I-04:** censored-flag and value-present counts of the 2024 holdout and the pre-2017 reserve.
- **E4:** the authors' EA GitHub table streamed through a process once, with no value printed.

### 1.4 Reserved unseen blocks still available (counts only; nothing new was counted from protected labels)

| Block | Counts on record | Clusters | Power (minimum detectable paired difference, 80 %) |
|---|---|---|---|
| **2024 holdout** (`M3/test`: H-M3 route 1 and H-GEO) | 214 events; GEO 210–214 usable per target (amendment App. A.1) | 33 sites, 19 domains | Development MDD 0.112–0.216 R² at α = 0.05/16 (`microbe_split_lodo_x001_report.json`). Holdout ×1 to ×2.38 (D2 rule √(1,215/214)): **0.27–0.51 R²** for H-M3 under the stamped scaling. |
| **Pre-2017 cross-release reserve** (H-M3 route 2, V3V4) | 190 events; **62 with a chemistry parent** (46 with all 7 GEO values) | 24 sites, 15 domains (22 / 15 with chemistry) | ≤ 62 rows for grab targets; descriptive in practice |
| **Test-B** (`M3/test_b`; 2025 events, NEON RELEASE-2027, expected late January 2027) | Unknown until the release. Estimate 200–300 events (281 in 2023 at release). | the same 33 sites | Pooled 2024 + 2025 roughly doubles the events, not the clusters. The site-cluster SE falls by at most √2: MDD ≈ 0.19–0.51. Adds **no** new domain. |
| **England `M3E/test`** (H3; evaluation-only, binding ruling) | 1,643 grouped runs; about 1,620 link by id | 22 letter groups (14–135 runs) | MDE Δρ **0.09–0.23** at prediction correlation r = 0.8 (ICC 0.02–0.20), 0.14–0.37 at r = 0.5 (deviations 02 §0). A determinand with MDE > 0.20 leaves the Holm family before labels. |
| GAS-3 dissolved gases | not downloaded (L5: owner's token go-ahead) | Test-B only (ruling B11) | not computable until joined |

**How small the gaps are.** The gaps any architecture has shown are 0.014–0.052 (per-target top-5 spread) on NEON
and are unknown on England. For comparison, a paired Spearman difference at 33 independent clusters needs Δρ ≈
0.27–0.59 to be detected after Holm over 8 (formula of deviations 02 §0, ρ = 0.3, r = 0.9–0.5; my arithmetic).

---

## 2. What round v2 tried and what it showed

Each row gives the arm (slot or key), its outcome as mean development R² on family P / G, the registry id, and
what it says about information versus capacity.

**New inductive biases**

| Arm | Outcome (P / G) | Registry | Information versus capacity |
|---|---|---|---|
| **D1 NicheInvert-S** (#6): a forward Gaussian-logit niche model per unit, inverted per sample (classical calibration in ter Braak's terms), with sequence-shrunk niches and a context prior | 0.1857 / 0.1989. **Gate failed on both conditions**: mean 0.1857 vs 0.294; 0 of 8 targets ≥ +0.03; deltas −0.095 to −0.248. | `0dd1bce4203f` → `f24d408cb4fe` | A new bias that carried *less* information than a raw table. It collapses variance: SD(pred)/SD(obs) 0.25–0.50 on 7 of 8 targets, and predictions shrink to the context prior (E35). The solver is not the cause (first-step failure 0.2 %, exact-Hessian 99.7 %). A model-class negative. |
| A0 (flat prior, κ = 0, no clip) | 0.1042 / 0.1453 | `5b5f1b540c4b`.. / `7afd5a0dd518`.. | Without the prior it is worse still; the prior was holding D1 up. |
| A1 (taxonomy prior) | 0.1940 / 0.2168 | `1fc689b730ca`.. / `4e2fe7d00e47`.. | A sequence prior and a taxonomy prior make no difference (≈ 0.01). |
| `xgb_nichez_context` (attribution control) | 0.1392 / 0.1775 | `907cd3503cc5`.. / `f3047d633814`.. | The inferred niche posterior holds less information than genus CLR (0.289). |
| WA-tol / WA-PLS (published inverse family) | 0.1935 / 0.3044 and **0.2813 / 0.3379** | `41788011f885`.., `de19a374e99a`.. | The *inverse* calibration family is competitive. It is the best model on pH, DIC and turbidity. The classical form (D1) is what failed, as SYNTHESIS §3.4 warned. |

**Representation, stacking and multi-task levers**

| Arm | Outcome (P / G) | Registry | Information versus capacity |
|---|---|---|---|
| **D3a V4-MR** (#7) | 0.3186 / 0.3758 | `b9c28a260a35`.. / `db059d3f98eb`.. | Equal to its cap twin `xgb_v4clr_3000` (0.3188 / 0.3704). The gain is the 3,000-unit cap, not the taxonomy levels: re-packaged information. |
| `xgb_gfo` (twin: genus + family + order) | 0.2792 / 0.3385 | `4ae6b2828848`.. / `1767edeecba5`.. | Taxonomy levels alone are below V4 units. |
| **D3b V4-MR-Stack** (#8) | **Not run.** Projected 98–107 CPU-h for P against 12 stamped. | E31–E33; ruling in E33 | Its twin `xgb_clr_stack` gains +0.004 (0.2930 vs 0.2893), so stacking on 17 co-measured analytes adds ≈ nothing. |
| `xgb_clr_stack` / `xgb_v4clr_mo` (B5 parity) | 0.2930 / 0.3572 and 0.2957 / 0.3560 | `05cc0ff25881`.., `fed01f832cf3`.. | Multi-task stacking and multi-output trees are not better than single-target trees. |
| RF[V4-CLR], TabPFNv2[V4-CLR] (never run before; required) | 0.2805 / 0.3514; 0.3050 / 0.3379 | `5330a1998cee`.., `5cf52cbbac97`.. | Trees, forests and an in-context foundation model sit within 0.04 of each other. |

**Arms not run**

| Arm | Outcome | Registry | Information versus capacity |
|---|---|---|---|
| D2 NicheGeo-Phys | **Not run** (gate) | `f24d408cb4fe` | — |
| D4 qPCR input (+QMP, G10) | The confound check ran: batch explains 0.49–0.74 of the load index, the laboratory 0.21–0.39. G10 was **never chosen**, because the GEO power file was not run. | `aebe3c13e662`..`01ea6ca3de74` (16 rows) | The input is mostly batch. Under OQ12 it is now "not run" (§6.5). |

**Earlier cycles (protocol §10.8 cap)**

| Arm | Outcome | Registry | Information versus capacity |
|---|---|---|---|
| Cycle 5 SeqSet[kmer V4] (#1, #2) | 0.269 (`lodo`), 0.235 (`lodo_x001`) | `a0a87727e011`.., `88faa22438c6`.. | The set model stays below the tables, and more rows did not help it. |
| Cycle 6 EMP-pretrained SeqSet (#4) vs control (#3) | **0.206 vs 0.246** | `1a4962b35e23`.., `8888c2c0336c`..; pretrain `ac5f84fa3630` | Pretraining on 4.7k unlabelled EMP communities *hurt*. Slot #5 was retired and MiCoDa was not fetched. |

**GEO track**

| Arm | Outcome | Registry | Information versus capacity |
|---|---|---|---|
| GEO-8 (G1, G3, G7, G8, G9) | 28 models with all 8 targets. Twelve models of five families lie within 0.034 (0.342–0.376). `r2_region_median` is negative for **all 28**. | E39 | The saturation replicates on a second target family. |
| `rf_clr_tuned` G | 0.3152 | `9a46330a5798`.. | Tuning does not help (P: 0.2489 vs 0.2520 untuned). |
| `xgb_clr_tuned` G | **Stopped by its job bound** at 2026-11-14T11:37:29Z after 2.9 h: 18 of 19 fold files, no merge, no registry row. **Not in the log.** | lane f status | Unreported (§3, item 1). |

**England tracks**

| Arm | Outcome | Registry | Information versus capacity |
|---|---|---|---|
| H3 England transfer | Stamped as evaluation-only. | `3df99e7999f8` | Guard at `717ee477…`. The second re-review returned fix_then_rereview and the fixes were made (E43). No third review is on record. The read stream has not started. |
| H4 England-internal | **Not run**: the label file has no site or date key. | ruling dev02 §2 | — |

**What round v2 showed, in one paragraph.** Three new levers were tried on 1,215 events at 33 sites, each with
its ablation and parity twin:
- a calibration inductive bias, a forward niche model inverted per sample (D1);
- multi-resolution units (D3a);
- multi-task stacking and multi-output fitting.

None moved the development ceiling. One lost 0.13. The others land inside the 0.02–0.04 band that five unrelated
model families already share.

The pooled ≈ 0.32 is between-region contrast. Within a held-out region, no model beats that region's own mean
(`r2_region_median` < 0 for every model on both families; `r2_anomaly` 0.15–0.23).

Adding 517 events of the same network bought +0.01. The binding constraint is **information and test power, not
capacity**. Round v2 confirmed the synthesis hypothesis on M3, with a measured table rather than an argument.

---

## 3. Open defects (first in phase 2), with fix plans

R = item from `REVIEW_REPORT_CODEBASE_2026-11-24.md`; O = found by M3 for this plan.

| # | Class | Defect | Fix plan (who) |
|---|---|---|---|
| 1 | Unreported result; failing comparator (O) | `xgb_clr_tuned`, family G, was stopped by the per-job watchdog at 2026-11-14T11:37:29Z (shard pid 4075296 on fold 18, rc 143). 18 of 19 folds were written; there was no merge and no registry row. The log ends at E44, at 08:43Z, so the stop is unrecorded. It is a **required** family-G comparator (§6: the stronger of tuned and untuned). The GEO power file refuses without it, and amendment §7.7 / §12 rule 10 make GEO **descriptive** if it is unfinished at the freeze. | (a) **M3:** log entry E45 records the stop, with the status-file lines. (b) **Lead ruling:** a rerun of fold 18 alone (zero-based; domain D19) is a new unit that has not started, so under the lead's E39 rule its bound may be derived from evidence outside it. The 18 finished folds of the same set took 0.77–0.86 CPU-h and about 47 min wall each at one thread, which gives a bound of about 1.3 h. Run fold 18, then the one merge. The killed shard produced no development metric, so by rulings §2.1 "Reruns" this is the same configuration. **Or** report it as not run and GEO as descriptive. I recommend the first, because it strengthens a comparator. |
| 2 | Unstamped protocol (O) | **Deviations file 03 has no stamp row.** `microbe_arch_v2_deviations_03_lead_rulings.md` says "STAMPED", but no registry row carries its sha256 (`8bb00f7c…`). Grep of the registry: 0 hits on the hash, and 0 on the file name. By its own Status section the file is therefore not in force. It fixes the names the EA guard exempts. | **Lead:** write the `microbe/prereg_snapshot` row (workstream `M3-microbe`) with `extra.sha256` mapping to `8bb00f7c6593301e13dd8f0d50a0f041c05e6896ee6a3401783cb38c60eaa4d1`. M3 changes nothing. |
| 3 | Missed stamped date (O) | Freeze candidate due 2026-11-30 (OQ12): **not sent**. Also missing: the GEO power file, the G10 choice row, the event-track development run (protocol §10.7: "before the freeze candidate"), and the dated systematic novelty search (§12 rule 18). | **Lead ruling** on the slip. M3's proposal: write the candidate as soon as items 1, 4, 5 and 6 close (item 11 must close before the lead's FREEZE), with every unfinished arm listed as **not run** (OQ12): D2, D3b, G5, G10/+QMP, `niche_s_qmp`, H4, cycle-6 #5. No new arm joins. |
| 4 | Unbuilt scoring code (O) | `scripts/eval/microbe_final.py` (Nov 9) and `microbe_freeze_candidate.py` (Nov 9) have **no GEO family**: no H-GEO scoring, no GEO table pins and no M\*_GEO. Amendment §7.7 and ruling I-05 require the scorer and guard extension, plus an independent review, **before** the candidate. | **M3:** extend both scripts and the guard tests, including the GEO protected-label loader under the open claim, both bootstrap units and Holm-8, then request the independent review. CPU only. |
| 5 | Unreproducible lead row (R, W2) | D1 gate rows `0dd1bce4203f` and `f24d408cb4fe` were written from stdin or `python -c`, so their code is not preserved. | **M3:** write `scripts/adhoc/microbe_d1_gate_recompute.py`. It is read-only and recomputes both conditions from the cited registry rows, printing the two numbers and the 8 deltas. **Lead:** run it and log an append-only provenance row citing its sha256. The values must reproduce (0.1857; 0 of 8; −0.095 to −0.248), or the discrepancy is reported. |
| 6 | Pinned files writable (R, W8) | The following are pinned by stamp row `421854a9d225` but are mode **664**: `microbe_split.json`, `microbe_split_lodo_x001.json`, `microbe_protocol.md`, `microbe_ea_protocol.md` and `events_microbe_protocol.md`. In addition, `scripts/train/microbe_freeze_split.py` overwrites the split without a guard. Current hashes still match their pins (`aaeb0530…`, `7580d2c8…`; checked 2026-12-07). | **Lead:** chmod 0444. **M3:** add a refuse-if-exists check to the writer, with a unit test (own script, not shared code). |
| 7 | Registry key hygiene (R, O2) | Stamp rows `3df99e7999f8` and `ea81ee3cefbb` carry workstream `microbe`, not `M3-microbe`. The EA guard filters on `M3-microbe`, so it cannot see rows written under the other key (deviations 03 §2.4). | Pointer row `ddf394788d3a` already exists. The EA driver (item 8) logs only under `M3-microbe`, and its review checks this. The lead uses `M3-microbe` for future M3 rows. |
| 8 | Guard not passed; driver missing (O) | The M3E guard is at `717ee477…` (E43). The second re-review returned fix_then_rereview. The fixes were made, but **no third review is on record**. `scripts/eval/microbe_ea_final.py` does not exist, and the guard refuses any freeze without it. | **M3:** write the driver to the deviations 03 §2.4 obligations. **Lead:** commission one review covering the guard at `717ee477…` and the driver. No EA acquisition before it passes. |
| 9 | Unreported results (R, W1) | M3 has **no RESULTS.md narrative**. | **M3** drafts the section below as a new file, `docs/results/microbe_round_v2.md`; the **lead** merges it, since RESULTS.md is shared. |
| 10 | Record errors (O) | (a) E39/E40 name the wrong best model on pH and DIC (§1.2). (b) E31/E33 report the D3b arithmetic but no registry row, so it lives only in the log. | **M3:** an append-only log entry with the corrected names, values and row ids. **Lead:** decide whether a `not_run` row is wanted for slot #8. |
| 11 | Commit hold (lead L1) | "A git commit and a public push must exist before any freeze on M3." 77 files were uncommitted on 2026-11-24. | **User decision** (§7). |

**Not M3 defects, but they touch M3.**
- **Review W6 (shared WQP loader).** It does not reach M3: no `sentinel/models/microbe` module imports `matchups`
  (checked by grep).
- **Review W4 (`hazards.py` coverage exemption).** It does not change M3's event labels, which use chronic
  snapshot state with no future-coverage rule. However, `hazards.py` sits in the NEON guard's import closure. A
  lead fix must land **before** the NEON freeze pins the closure hash; otherwise the guard refuses the look.

**What the M3 RESULTS section must report (item 9)**
1. Status: no look, no label.
2. Phase 1 and cycles 1–6, with the selection-bias caveat, the permutation nulls (8 of 8 real above all nulls)
   and the site-identity probe (96.2 % site, 98.3 % domain).
3. The cross-release level shift and the SC exception.
4. Round v2, from the §2 table:
   - D1's negative with its mechanism and gate rows;
   - V4-MR as a cap effect;
   - the WA family's showing;
   - the GEO table.
5. The saturation record (E35, E37, E39), with `r2_region_median` beside every pooled figure (campaign rule of
   2026-11-14).
6. Every arm not run and why: D2, D3b (with the CPU arithmetic), H4, G5, G10/+QMP, GAS-3, cycle-6 #5, MiCoDa.
7. The unfinished `xgb_clr_tuned` G.
8. Process records:
   - E43 (a test wrote into the real runs root; removed, row `7ff269f78b5a`);
   - E44 (a stamped file edited and reverted);
   - the D1 gate row's provenance.
9. The I-04 and E4 exposures.
10. The count of configurations tried, SENTINEL versus baseline.

---

## 4. Literature check, dated 2026-12-07

**How it was done.** WebSearch and WebFetch were available. One helper sub-agent ran the broad sweep (questions
Q1–Q5 below), and I opened the load-bearing items myself. Each item is tagged:
- **[opened]**: I fetched the page today and read the stated fact.
- **[unverified]**: the helper's report, a search snippet, or an earlier session. It is not to be quoted as a
  number without re-checking.

ScienceDirect and one PMC page refused automated fetches (403 or a bot check). Where that happened, the metadata
was opened through Crossref or the bioRxiv API instead.

### 4.1 Strongest published methods for the exact task (16S/ASV → freshwater chemistry)

| Work | Task, data and split | Reported numbers | Code, and can it be re-run on our split? | Tag |
|---|---|---|---|---|
| Warren J, de Vries C, Hunt LH, Thorpe AC, Busi SB, Kelly MG, Simons D-L, Taylor JD, Read DS, Walsh K. "Discovery of nitrogen-responsive microbial indicators as metrics of freshwater ecosystem health." *Water Research* 300:125959 (2026). doi:10.1016/j.watres.2026.125959. Accepted manuscript: nora.nerc.ac.uk/id/eprint/541561 | 1,574 biofilm samples at 694 English sites; 547 sites were visited twice. V4 515f / 806r-modified; DADA2; SILVA 138.2; 699 genera. RF and XGB on genus relative abundance → log10 nitrate-N and TON, as means of measurements within three months. **"70/30% train/test split with a random [state]"**: not site-blocked. | Test R²: RF 0.596 / 0.597; XGB **0.654 / 0.650** (nitrate-N / TON). CV R²: RF 0.632 / 0.636; XGB 0.668 / 0.670. Not a bar: the split puts the same sites on both sides. | **Yes.** The paper's table prints the **optimal hyperparameters per model and target**. Example, XGB nitrate-N: `max_depth` 3, `learning_rate` 0.1, `n_estimators` 300, `min_child_weight` 6, `subsample` 0.8, `colsample_bytree` 0.7. **OQ8 can therefore use the published values rather than a reduced search.** Scripts: `github.com/Micro-Biology/Warren_et_al_-_microbial_indicators` (RF and XGB with `RandomizedSearchCV`; no licence). | Article text [opened: NORA PDF, text extracted]. Metadata [opened, Crossref]. Repository [opened]. |
| Hermans S, …, Lear G. "Exploring freshwater stream bacterial communities as indicators of land use intensity." *Environmental Microbiome* 19:45 (2024). doi:10.1186/s40793-024-00588-z | 600 stream-biofilm samples, merged to 204 sites, New Zealand, V4 515f/806r. RF with defaults. 80 / 20 site-stratified random split, 100 repeats. | Log stream N R² **0.02**; mean annual air temperature **0.69**. | Trivially re-runnable: it is our RF[genus] baseline family. | [opened] |
| Bell E, Garefelt K, Jurdzinski KT, Delgado LF, Johansson F, Karlson B, Andersson AF. "The marine microbiome can accurately predict its chemical and biological environment." bioRxiv doi:10.64898/2026.01.25.701552 (2026-01-25). Per the helper, it is now published in *Communications Earth & Environment* 7:519 (2026). | 397 Baltic **seawater** samples, 16S and 18S. "Random Forest models performed about as well as more complex machine learning methods"; transfer to independent datasets had "mixed success". The helper adds: 18 stations, V3–V4, 10-fold CV not blocked by station, plus a temporal transfer test. | Helper: mean R² XGB 0.786 vs RF 0.778; XGB beat RF and TabPFN; raw ASVs beat autoencoder embeddings. | Helper: `github.com/EnvGen/EnvPredict`. The task is marine, not freshwater. | Preprint abstract [opened, bioRxiv API]. Journal version, numbers and code [unverified: nature.com redirected to a login] |
| Thorpe AC, Busi SB, Warren J, Newbold LK, Taylor JD, Walsh K, Read DS. "River Microbiomes as Sentinels of National-Scale Freshwater Ecosystems." *Global Change Biology* 32(3):e70809 (2026) | Descriptive. The source of the CC BY England chemistry file (Zenodo 18668846). | — | — | Metadata [opened, Crossref] |
| ter Braak & van Dam 1989 (WA, WA-tol); ter Braak & Juggins 1993 (WA-PLS) | Classical diatom transfer functions. | On our split: WA-PLS is the **best development model on pH (0.679), DIC (0.871) and turbidity (0.235)**. | Re-implemented and run in M3 (§2). | DOI-checked 2026-11-10 [unverified today] |
| Hollmann et al. 2025, *Nature* 637:319 (TabPFN v2) | In-context tabular foundation model. | On our split: 0.291 (genus), 0.305 (V4). | Run (§2). | [unverified today] |

**Also found by the helper** (all [unverified]):
- **Hermans 2024's "stream N"** is a *modelled* annual-mean TN (FENZ), not a measurement.
- **Process Safety and Environmental Protection 2025.** RF on river 16S for water-quality indicators and
  micropollutants (sciencedirect pii S0957582025010304). Snippet only: the split and metrics were not seen.
- **Crump BC et al. 2026**, *ISME Communications* 6:ycag029. The only watershed-blocked design found:
  leave-one-watershed-out over 4 US watersheds, 181 samples, V4. The target is **beta diversity, not chemistry**.

**Reading.** I found no published 16S → freshwater-chemistry method evaluated on held-out regions or on a second
network. Every published number above comes from a random or site-stratified random split, so none is a bar on a
blocked split. The published *methods* that must be re-run are tree ensembles on genus tables (Warren, Hermans),
the WA / WA-PLS transfer functions, and TabPFN. All of them are already run on our split, or are scripted
comparators for H3.

### 4.2 Larger public 16S datasets with paired chemistry, and their disk cost

**No open dataset with ≥ 300 independent sites and same-visit chemistry was found.** The England data is the only
one at that scale, its chemistry is a 3-month mean rather than same-visit, and it is already M3's reserved test
block. The helper's search quota ran out part-way, so "not found" is not exhaustive.

| Source | Size and matrix | Paired chemistry and keys | Licence, access and disk | Verdict for M3 | Tag |
|---|---|---|---|---|---|
| **EMP release 1, freshwater** (on disk) | 4,723 samples, 7 studies, V4 150 bp. **2,969 remain after the 10-km NEON exclusion** (`microbe_emp_exclusion.json`). | After exclusion, counted by me, counts only: pH 1,356 samples / 4 studies / **71 locations**; NO3 172 / 2 / **47**; DO 1,092 / 1 / 5; PO4 75 / 1 / 3; SO4 0. | Open; **0 new disk** (0.19 GB already held) | A small training add-on for pH and NO3 only, and study-confounded | counts [mine, inventory script] |
| **England EA biofilm** (Warren, Thorpe) | 1,643 runs at about 700 sites (594 sampled twice), V4 515F, 2021–23 | 3-month means of about 14 determinands. The label file has **no site or date key** (E8). | CC BY (Zenodo 18668846); reads ENA PRJEB90117; < 0.3 GB kept | **Already the reserved `M3E/test` block.** Evaluation only, by binding ruling. | [opened: paper; E8 header] |
| **LakePulse, Canada** | 664 lakes; 16S for 621 (Onana et al. 2025, *Environ Microbiol* 27:e70037) | Public subset: Kraemer et al. 2020, *ISME J* 14:3011, **212 lakes, V4**, same-sample DOC, DIC, TN, ions and DO (no TP or pH). The portal's values are "rounded, scaled, binned". | ENA **PRJEB38100**: I opened its run report (2017 dates; about 36k–126k reads, ~10–30 MB per run → about 4 GB streamed, < 0.1 GB kept). The licence of the full-precision chemistry is **unknown**. | A candidate for R3-B training **if** the chemistry is open at full precision | ENA [opened]; the rest [unverified] |
| **NOMIS glacier-fed streams** (Ezzat et al. 2025, *Nature* 637:622) | 152 streams, 868 **sediment** samples, V3–V4 341F/785R | Helper: same-visit temperature, pH, conductivity, DO, turbidity, NH4, NO3, SRP and DOC | **Zenodo 13897903, CC BY 4.0** [opened]. `Processed_Data.zip` is **6.3 MB** and holds "ASV and taxonomy tables, metadata, and a tree". Whether ASV sequences are included is unverified. | A candidate for R3-B training (a different matrix, and extreme sites) | Zenodo [opened]; chemistry [unverified] |
| **Lakes380, New Zealand** (Atalah et al. 2026, *Ecol Evol* 16:e72818) | 181 lakes with water-column 16S, V3–V4, sampled once | Chl-a, TN, TP, DOC; whether same-visit is unstated | SRA PRJNA762383 (+3) | Candidate, only if same-visit chemistry is confirmed | [unverified] |
| Joint Danube Survey 2 (Savio et al. 2015) | 96 sites, 132 samples, V3–V4 OTUs | In the ICPDR database (access unknown) | SRP045083 | Too small and old; no | [unverified] |
| EPA NARS (NLA 2012/17/22; NRSA 2013–14/18–19/23–24) | **No 16S or microbial-community product.** NRSA 2018–19 has algal plastid-23S metabarcoding (Schulte et al. 2024). | — | — | No | [unverified, helper opened the EPA data page] |
| WHONDRS; GROW (Borton et al. 2025, *Nature* 637:103) | metagenomes; 97 corridors / 106 sites | yes | ESS-DIVE / PRJNA946291 | Not 16S; no | [unverified] |
| GWMC (Wu et al. 2019, *Nat Microbiol* 4:1183) | about 1,200 **activated-sludge** samples from 269 plants | plant operations | — | Wrong matrix; no | [unverified] |
| MGnify freshwater | 321 studies, 6,846 amplicon samples. v6 (2026-07-23) adds DADA2 ASVs. | "Sparse": core MIxS only on the sample checked | small per study | A pretraining corpus at most; not labelled data | [unverified] |
| MiCoDa (GBIF doi:10.15468/ver9ne); MicrobeAtlas | > 30,000 samples (515–806, CC BY); > 2 million (CC BY-NC) | **none** | GB scale | Pretraining only, which cycle 6 argues against | [unverified] |

**What this means.** The "much larger dataset" that would change M3's power does not exist openly. A hypothetical
example is NRSA-scale 16S with same-visit chemistry at 1,000+ sites. The realistic additions are:
- 150–212-site networks of other matrices (lake water, glacier-stream sediment);
- EMP's 47–71 locations.

Even pooled, these raise the training sites from 33 to a few hundred; they do not create a high-power test block.
Disk is not the constraint: everything above that is usable fits inside the M3 5 GB cap (≤ 0.5 GB kept), with ≤ 10
GB streamed and deleted.

### 4.3 Sequence-aware and phylogeny-aware prior art (2023–2026)

**None of it does water-chemistry regression** (helper Q3).
- Yoo & Rosen 2025 (arXiv 2508.11075) [opened, abstract]: an abundance-aware set transformer for classification.
  Its baselines are pooling variants, not RF or XGB.
- SetBERT (*Bioinformatics* 2025, btaf370); MGM / MGM2 (genus tokens); BiomeGPT (human metagenomes); DNABERT-2 /
  DNABERT-S / BarcodeBERT (no microbiome sample-level task). All [unverified].
- **Micro16S** (Bishop et al. 2026, bioRxiv 10.64898/2026.03.21.713432) [unverified]: phylogeny-supervised 16S
  embeddings, "largely invariant" to the 16S region. Classical ML baselines **outperformed** it on six
  classification tasks. This is the nearest prior art to R3-C and weakens both its novelty and its expected
  gain (§6.3).
- **Pope et al. 2025** (*PLoS Comput Biol* 21:e1011353) [opened]: an ASV-token transformer pretrained on 18,480
  American Gut samples.
  - In-domain, "the simple, random forest based classifier shows the best performance across the board".
  - Cross-study, the transformer "consistently achieves better performance" on the Halfvarson IBD set, while the
    RF "drops substantially". The helper reports AUROC 0.805 vs 0.530 [unverified number].
  - Tataru & David 2020 (co-occurrence embeddings; cross-study recall 0.63 vs 0.02) points the same way
    [unverified].
  - **This is the one published hint behind R3-A:** sequence- or embedding-based models lose in-domain and can
    win across studies. It comes from host phenotypes, not chemistry.
- Janssen et al. 2018 (*mSystems*; SEPP fragment insertion merging V2 and V4, qualitative); PhILR (Silverman et
  al. 2017). Both [unverified]. They are representations a GBM can be given (§6.4).

### 4.4 Cross-primer transfer

**No study found trains on one variable region and tests on another with region as the controlled factor.** The
nearest is Sze & Schloss 2016 (*mBio*; obesity, 10 studies), where region is confounded with cohort [unverified].

M3's own cross-release route (V4V5 → V3V4) is therefore among the first such region-controlled designs on any
task. It is already a pre-registered H-M3 route, and its development result is SC only (§1.2).

### 4.5 Novelty checks (web searches run on 2026-12-07; recorded here, and owed as a dated entry in `docs/novelty_checks/microbe.md` in phase 2)

| Claim | Queries (helper unless marked) | Nearest prior art | Status |
|---|---|---|---|
| (a) 16S → stream or lake chemistry under leave-region-out or **cross-network** evaluation (H3; R3-A; R3-B) | "microbial community 16S predict water chemistry transferability across regions leave-one-region-out stream lake"; "microbiome biomonitoring model trained in one country tested in another river bacteria 16S water quality transferability spatial cross-validation" | Crump 2026 (watershed-blocked, beta diversity); Bell 2026 (temporal hold-out, marine) | **None found.** First-in-class at web-search level. |
| (b) Contrastive, region-invariant 16S unit embeddings for cross-primer community models (R3-C) | three queries, incl. "contrastive learning 16S rRNA variable regions positive pairs same gene region-invariant embedding" | **Micro16S (2026)**: region-invariant by phylogenetic supervision; its pair construction is not visible | Not found as designed, but close prior art exists |
| (c) 16S → dissolved CH4 / N2O / CO2 (GAS-3) | four queries | **Wang et al. 2024**, *Commun Earth Environ* 5:784: Dongting Lake, 20 sites × 2 seasons, RF on *sediment* 16S → surface-water gases, no validation design stated [unverified] | The task has prior art. "Water-column 16S under LODO" is not found. |
| (d) NEON aquatic 16S → chemistry | four queries | LaBrie et al. 2026 (*L&O Letters*): the reverse direction (chemistry → benthic communities, 23 NEON streams) [unverified] | **None found** |
| (e) A bounded sequence residual with clustered vocabulary dropout for out-of-vocabulary units at cross-network transfer (R3-A) | not searched as a phrase; nearest from Q3: Pope 2025, Yoo & Rosen 2025, SetBERT | — | **Owed before the R3-A amendment** |

The amendment's rule 18 still applies: there is no novelty or first-in-class *wording* until a systematic
database search (Scopus / Scholar / PubMed, which I do not have) is recorded.

---

## 5. Diagnosis: why M3 is not SOTA now

In order of how hard each constraint binds, with the evidence.

1. **Test power (binding for every NEON block).**
   - Every NEON block has 33 site clusters, and the domain unit has 19.
   - The development MDD is 0.105–0.216 R²; the stamped holdout scaling gives 0.27–0.51.
   - The observed spread among the top five models per target is 0.014–0.052. Their CI half-widths are 0.09–0.21.
   - Test-B doubles the events, not the clusters.
   - No NEON-trained model difference of the size seen so far can be detected on any NEON block, whatever the
     architecture.
2. **Information (binding for development).**
   - The effective n is about 32 sites: the community identifies the site 96.2 % of the time.
   - The pooled skill is between-region contrast: `r2_region_median` < 0 for all models; `r2_anomaly` 0.15–0.23.
   - +517 events of the same network gave +0.01.
   - Five unrelated model families tie inside 0.02–0.04 on both target families.
   - Tuning lowers scores: XGB 0.289 → 0.282, RF 0.252 → 0.249.
3. **Data size for learned representations.**
   - Set models over DNA-encoded units are 0.05–0.15 below the tables (0.174–0.269).
   - EMP pretraining at 4.7k samples hurt (0.206 vs 0.246).
   - M5's BioSet became the best single model only at about 180k rows (SYNTHESIS §3.4 item 2).
   - Inside NEON, out-of-vocabulary units are about 0.4 % of held-out read mass (plan C9). The one thing a
     sequence-aware model can do that a table cannot is therefore worth almost nothing inside NEON.
4. **Inductive bias: tested, not missing.**
   - Two new biases were tested: classical inversion (D1) and multi-resolution / multi-task (D3a, the stacking and
     multi-output twins).
   - Both were negative or null with their ablations.
   - The best low-capacity published family (WA-PLS) already wins 3 targets (pH, DIC, turbidity). That is the
     signature of an information-limited task, not a capacity-limited one.
5. **Transfer: the only regime with large between-model gaps.**
   - Across the primer and release change, the representation moves SC R² by +0.16 to +0.34 (V4 units vs genus).
     The direction-dependence shown in §1.2 says this is not robust.
   - Level shifts make pooled R² negative for every model on 7 of 8 targets. Rank metrics are the honest response,
     and England (H3) uses them.

**Verdict.** M3 is not SOTA because of test power and information, not capacity. No architecture can fix a
33-cluster test. The only levers left are:
- tests with more independent sites;
- training data from more networks;
- the one regime (cross-network transfer) where representation has shown gaps the size of an MDE.

Round 3 should therefore spend almost nothing on NEON-internal architectures.

---

## 6. Proposals

### 6.0 Ranking: expected P(scoped label) per GPU-hour

The ranking is honest about the absolute level: every candidate is unlikely. GPU-hours are not M3's constraint
(GPUs 0, 1 and 3–9 were idle at 15:30 EST today). CPU-hours and the number of test clusters are, so both are
given.

| Rank | Candidate | Test block | P(label) | GPU-h | CPU-h | Verdict asked of the lead |
|---|---|---|---|---|---|---|
| 1 | **R3-A SeqShare-X**: bounded sequence-shared residual for out-of-vocabulary units at transfer | `M3E/test` (existing, unspent) | ≈ 0.02–0.03 | ≤ 2 | ≈ 30 | **go**, behind two label-free gates and one development gate |
| 2 | **R3-B XNet**: multi-network training ("more data"), R3-A's model with parity tables | `M3E/test`. No new external block qualifies (§4.2). | ≈ 0.02, or ≈ 0.03 if LakePulse chemistry is open | ≤ 4 | 40–80 | **conditional go**: needs ≥ 2 qualifying sources (§6.2) |
| 3 | R3-C RegionFree-16S: contrastive, region-invariant unit encoder plus set pooling | none qualifies | ≈ 0.01 | 15–25 | ≈ 10 | **no-go this round**; prior art Micro16S (§6.3) |

Not ranked, because it is not a new model: the **already-stamped H3 look** with the NEON-frozen M\* and
M\*_GEO, at 0 GPU-h.
- It carries most of M3's realistic chance: about 0.05–0.07 as stamped, and about 0.04–0.05 once the comparator
  tightenings of §6.1 are added.
- The reasoning: development cross-release SC showed V4 units ahead of genus by +0.16 to +0.34 R² in one
  direction only (§1.2), and England adds a matrix shift.
- It is on the critical path of R3-A and R3-B and is sequenced in §6.6.

### 6.1 R3-A SeqShare-X: a bounded sequence residual for out-of-vocabulary units at transfer (rank 1)

**Why this and nothing bigger.** The one thing a sequence-aware model can do that a table cannot is use reads
whose exact unit was never seen in training. Inside NEON that is about 0.4 % of held-out read mass, and every
sequence model lost there. At NEON → England transfer (a different matrix, network and laboratory) the share is
unknown and plausibly large. This is the only test that can tell whether the SeqSet idea of round v1 has any
value. It is gated label-free, so it costs almost nothing if the premise is false.

**Architecture (what is new).** The prediction is anchor + bounded residual.
- **Anchor `a(x)`:** the NEON-frozen M\* (expected Ens[V4-Ridge + V4-XGB]) for the primary heads and M\*_GEO for
  the GEO heads. They are applied to England exactly as frozen; out-of-vocabulary (OOV) windows are dropped, as
  stamped. There is no refit.
- **Residual `r(x) = s · Σ_k π_k g_θ(φ_k)`** over **all** retained windows of the sample, including OOV ones:
  - `φ_k` is a frozen, label-free embedding of the 150-bp harmonised window: the 5-mer profile, then PCA-64 fitted
    on NEON-development and EMP windows only.
  - `g_θ` is a small MLP (64 → 32 → heads), a DeepSets mean-pool.
  - It is trained on the anchor's NEON leave-one-domain-out out-of-fold residuals.
- **Clustered vocabulary dropout (the new training device).** NEON units are clustered at 97 % identity (k-mer
  distance, label-free). In each epoch every unit of a random 30 % of clusters is removed from each training
  sample before pooling, and the sample is renormalised. This trains `g_θ` to predict from related units when the
  exact unit is absent, simulating the vocabulary shift of a new network.
- **Bound:** `s ∈ {0, 0.25, 0.5, 1}` is chosen by inner domain-grouped CV on NEON. `s = 0` switches the residual
  off.
- Seeds 0–2. Ruling B4 applies: each seed must beat each comparator.

**Falsifiable claim (what it carries that a GBM lacks).** Reads in England windows that are absent from NEON carry
rank information about England chemistry:
- a table GBM discards those reads;
- nearest-neighbour reassignment (the matched control) lends each read to one NEON column;
- `g_θ` shares a learned response across sequence space, trained under simulated vocabulary loss.

**Ablations, each of which switches one novelty off.** All are counted and none is selectable.
- (i) **Residual off** (`s = 0`). This is M\* itself, which is already in the EA list.
- (ii) **Vocabulary dropout off.**
- (iii) **Sequence off:** `g_θ` is replaced by a per-unit learned scalar, so OOV units contribute 0.

**Gates.** These are fixed now, before anything is computed. I have computed none of these quantities; the
England stream has not run.
- **G-A1 (label-free, after the England read stream, before the ids freeze):** the median per-sample OOV read
  share (150-bp view; England windows absent from the NEON development vocabulary) is ≥ 0.25.
- **G-A2 (label-free, same time):** at least 0.30 of the OOV read mass lies more than 3 mismatches from every NEON
  development window. Below that, nearest-neighbour reassignment already recovers it.
- **DG-A (development, NEON only, after the round-3 stamp):** both of the following must hold, or A is not
  carried to England:
  - on `lodo` with a **simulated vocabulary shift**, A's mean pooled Spearman over the 8 primary targets is ≥
    V4-XGB-nn + 0.02. In the simulation, a random 30 % of the 97 % clusters is removed from the *training* folds
    only (seeds 0–2 for the draw), so their units are out of vocabulary in the held-out domain. The anchor and
    every table model are refitted on the reduced vocabulary;
  - with no removal, A's mean pooled R² is ≥ M\* − 0.01.
- Any gate fails → A is reported as not run, with its numbers.

**Data.**
- NEON development (on disk) and EMP (on disk; used only for the PCA).
- The England windows from the stream already approved under M3E §2.3: under 0.3 GB kept, 25–37 GB streamed and
  deleted run by run.
- New disk ≤ 0.5 GB including embeddings. **No new download.**

**Test block: `M3E/test`, the existing reservation.** It is unspent, and its label file has not been downloaded.
- New Holm family "H3-A": one hypothesis per determinand that is confirmatory under the deviations 02 §0 rule
  (≤ 9 including TON).
- A must beat **every** comparator below (intersection–union), with the 22-group cluster bootstrap (B = 2,000).
- This needs the brief's **round-3 amendment, `docs/preregistration/microbe_round3_amendment.md`**, stamped
  **before** the ids freeze. Below it is called "file 04", because it must also serve as arch-v2 deviations file
  04: file 03's rule requires that for the guard-constant change, and lead clarification L3 requires it for the H3
  comparator changes. If the lead prefers, those H3-only items can go in a separate
  `microbe_arch_v2_deviations_04.md`. That file fixes the model-list slot (ruling
  B8 caps the EA list at 5; A takes the "§11.1 runner-up" slot, which is empty when the runner-up is of M\*'s
  family), the comparators and the gates. It also adds a pre-look metric name for the gate row (`oov_gate`) to
  the deviations 03 constants, with guard tests; a change to those constants needs file 04 by file 03's own rule.

**Power (counts only).**
- Against its own anchor the prediction correlation will be high (r ≈ 0.9), so MDE(Δρ) ≈ 0.06–0.16 (Holm-8,
  n_eff 600 → 90).
- Against the genus and nearest-neighbour comparators (r ≈ 0.5–0.8), MDE ≈ 0.09–0.37 (deviations 02 §0).
- At ICC 0.20 most determinands leave the family before labels.

**Comparators.** All are trained on NEON only, with the same rows and the same seed rule.
- **Published:**
  - The Warren et al. 2026 recipe: RF and XGB on genus relative abundance.
    - For TON and nitrate it runs at the **published optimal hyperparameters** that the paper's table prints
      (opened today, §4.1; this closes OQ8).
    - For the other determinands, which have no published optimum, it uses the search space and budget in the
      authors' scripts.
  - Genus labels for that recipe come from **(i)** the stamped exact-window mapping and **(ii)** a naive-Bayes
    classifier applied identically to NEON and England windows. (ii) is a strengthening proposed for file 04: the
    stamped mapping leaves OOV windows unassigned, which handicaps the published method exactly where A claims
    its gain.
  - **WA-PLS[V4]**, the best development model on pH and DIC.
- **Simple:**
  - tier-0 (GlobalMean, Ridge[DOY]);
  - RF/XGB[genus-CLR], tuned or untuned as frozen;
  - **the per-head strongest simple baseline frozen at the NEON freeze** (amendment §6). Deviations 02 §4.3 omits
    it, so without it an England "SOTA" label would not meet §15.1. This is a tightening for file 04, and it
    applies to H3 as well as to H3-A;
  - **V4-XGB-nn** and **V4-Ridge-nn**: OOV windows reassigned to the nearest NEON window, label-free;
  - **SeqBin-XGB**: XGB on abundance histograms over 256 k-means bins of `φ`, with OOV windows included by nearest
    bin. This is the fixed-featurisation version of `g_θ`.
- **Matched ensemble control (X8):** Ens[V4-Ridge-nn + V4-XGB-nn], plus the baseline-only Ens[Ridge + XGB] on
  genus.

**Cap, compute and ETA.**
- 4 counted configurations (1 claim + 3 ablations); no spare.
- GPU ≤ 2 GPU-h through the lock helper. The residual MLP takes minutes per fold-seed and could run on CPU.
- CPU ≈ 30 h at ≤ 6 threads:
  - k-mer PCA and 97 % clustering, 1–2 h;
  - nearest-neighbour reassignment, about 1 h;
  - SeqBin-XGB and the two -nn tables on `lodo`, 6–8 h (basis: `xgb_v4clr` P ≈ 1–2 h per model);
  - the DG-A simulation, which refits the anchor and the -nn tables over 3 vocabulary draws, about 10 h;
  - classifier genus, about 2 h;
  - the Warren recipe: published values for TON, and the scripts' search for the other heads, sized before it
    runs (≤ 8 h assumed).
- Wall ≈ 3 weeks. The time is gated by the NEON freeze, the guard review, the 7 h read stream (bound 10.5 h), the
  file-04 stamp and the ids freeze, not by compute.

**Kill criteria.**
- G-A1, G-A2 or DG-A fails.
- The inner CV picks `s = 0`.
- The ICC bound leaves < 2 confirmatory determinands (the family is then descriptive, deviations 02 §0).
- The budget is exceeded: 2 GPU-h or 35 CPU-h.
- Any England label is touched before the EA freeze.

**P(label) ≈ 0.02–0.03.**

| Step | P |
|---|---|
| Both label-free gates pass | 0.4 |
| DG-A passes, given the gates | 0.35 |
| Δρ clears 0.06–0.23 against every comparator on ≥ 1 confirmatory determinand, all seeds, after Holm | 0.15–0.2 |

Inside NEON every sequence-aware model trailed the tables by 0.05–0.15. The only mechanism A adds is OOV use. Even
when OOV mass is large, the nearest-neighbour control captures what lies close by. **Expected value, honestly:** a
clean answer to "does sequence-awareness help cross-network transfer?" at the only block that can measure it, most
likely negative.

### 6.2 R3-B XNet: training on more than one network (rank 2, conditional)

**What it is.** The brief's "more data" lever, done with parity. Labelled rows from other networks are added to
training for **every** model, and the result is tested on `M3E/test`.

§4.2 settles the scale. No open network qualifies as a new high-power **test** block, so R3-B is a training-side
lever only. The candidate sources are:
- EMP (on disk): pH at 71 locations, NO3 at 47;
- NOMIS: 152 glacier-fed streams, sediment, CC BY, a 6.3 MB processed zip;
- the LakePulse public subset: 212 lakes, V4; the chemistry licence is unknown;
- Lakes380: 181 lakes; whether the chemistry is same-visit is unknown.

**Qualification, fixed now, before any external label is opened.** A source joins only if it meets all of these:
- (q1) an open licence covering research use and derived tables;
- (q2) its units contain the 150-bp harmonised window, or it publishes ASV sequences from which the window can be
  cut;
- (q3) same-visit (≤ 24 h) chemistry for ≥ 2 heads that England also scores (pH, conductivity, DO / DO % sat,
  DOC, NO3/TON, NH4, TP, Cl);
- (q4) a site key and a date key;
- (q5) no overlap with ENA PRJEB90117 or any EA/UKCEH project, and > 10 km from every NEON site;
- (q6) ≤ 1 GB kept per source and ≤ 5 GB in total.

**If fewer than 2 sources qualify, R3-B is not run.**

**Model.**
- R3-A's anchor and residual, refitted on the pooled rows. The sequence residual is what lets networks with
  different exact windows share information.
- One intercept per network and head, removed before fitting, so that laboratory and matrix level shifts are not
  learned as chemistry.
- **What a GBM lacks:** only the residual's sequence sharing across networks. The rows and the intercepts are
  given to every comparator.

**Ablation (the "more data" switch).** The same model trained on NEON only. The gap between pooled and NEON-only
training, for each model, is the data result. It is reported whatever it shows.

**Comparators.** The full R3-A list, every one refitted on the same pooled rows with the same intercepts. The
matched ensemble control is the same as in R3-A.

**Test block and power.** `M3E/test`, new family H3-B, limited to determinands carried by ≥ 2 qualifying sources.
- MDE(Δρ) as for H3: 0.09–0.23 at r = 0.8.
- Pooled vs NEON-only for the same model (r ≈ 0.9): 0.06–0.16.

**Cap, compute and ETA.**
- 2 counted configurations: pooled, plus the NEON-only ablation.
- GPU ≤ 4 GPU-h.
- CPU 40–80 h: read streams for LakePulse and Lakes380 of about 2–4 h each, and refitting every comparator on the
  pooled rows (30–50 h).
- Disk ≤ 0.5 GB kept and ≤ 10 GB streamed.
- About 2 weeks after R3-A, because the licence and key checks come first and the protocol and stamp precede any
  download of external chemistry.

**Kill criteria.**
- Fewer than 2 sources qualify.
- On NEON folds, the pooled model's development LODO is more than 0.02 below NEON-only.
- The budget is exceeded.
- The dev02 §0 rule leaves < 2 confirmatory determinands.

**P(label) ≈ 0.02** (≈ 0.03 if LakePulse's full-precision chemistry is open). By parity every extra row also goes
to the GBM, so the label still needs an architecture gap.

**What R3-B is really for.** It answers the user's directive directly: does data from more networks move
cross-network transfer for *any* model? **If the lead weighs the label, rank R3-B below R3-A. If the lead weighs
"more data first" (campaign rule 4), R3-B is the experiment, and R3-A is its model.**

### 6.3 R3-C RegionFree-16S: contrastive region-invariant unit encoder (rank 3, no-go this round)

**Design (recorded so the idea is not lost).**
- In-silico windows of each variable region (V1–V3, V3–V4, V4, V4–V5, V6–V8) are cut from the same full-length
  16S reference (SILVA SSU NR99 or the GTDB SSU set; under 1 GB).
- The positive pairs are windows of the same gene; InfoNCE trains a 64-d encoder.
- Every amplicon, from any primer, then maps to one organism-level space, and the SeqSet or SeqShare residual
  pools over it.
- Ablation: the same encoder trained on one region only.
- Matched control: genus via a naive-Bayes classifier (the classical cross-region bridge).

**Why no-go.**
- Every block M3 can score contains the harmonised V4 window: NEON .001 V3V4, NEON .002 V4V5, EMP V4 and England
  V4 515F. Exact V4 harmonisation already aligns them; for example, 81.8 % of NEON .002 read mass is present
  exactly in EMP. The encoder would bridge a gap that no available test block has.
- Cost: 15–25 GPU-h plus about 1 GB of references.
- P(label) ≈ 0.01.
- Prior art: **Micro16S** (2026, §4.3) already produces region-invariant 16S embeddings, and classical ML beat it
  on six classification tasks. Both the novelty margin and the expected gain are small.
- I would revisit only if a labelled network sequenced on a non-V4 region and passing the §6.2 criteria appears.
- Its prior-art search (§4, Q5b) is on file for that case.

### 6.4 (no fourth architecture)

I considered and rejected the following; each would spend compute against the diagnosis of §5.
- **A bigger or pretrained set transformer on NEON** (MiCoDa-scale pretraining). Cycle 6 was negative at 4.7k
  samples, and M5 needed about 180k labelled rows.
- **Fine-tuned DNA language models on V4 windows.** Whole-amplicon DNABERT-S scored 0.174, and mean-pooled DNABERT
  −0.006.
- **A Siamese within-site anomaly model.** `r2_anomaly` is 0.15–0.23 for every family, and GBM parity on the
  difference features is trivial.
- **GNNs on co-occurrence and domain-adversarial losses.** These were already rejected in round v2 (19 domains,
  1–3 sites each).
- **Phylogeny-aware representations** (PhILR balances, or placement on a common reference tree such as
  Greengenes2 [search result only, not opened: McDonald et al. 2023, *Nat Biotechnol*,
  doi:10.1038/s41587-023-01845-1]). These are *inputs* a GBM can be given under parity. Round v2's closest test,
  V4-MR with genus, family and order levels, gained nothing over its cap twin (0.3186 vs 0.3188). They are
  therefore a representation, not an architecture that a GBM lacks.

### 6.5 Pending round-v2 arms: continue or kill

| Item | Decision | Why |
|---|---|---|
| `xgb_clr_tuned` G, fold 18 + merge | **Continue** (lead ruling, §3 item 1) | A required comparator, and a strengthening. Without it GEO is descriptive. |
| GEO power file (`microbe_geo_power.py` at `2eeabb69…`, once) | **Continue** after fold 18 | Required for the freeze; authorised by row `ea81ee3cefbb`. |
| G10 / D4 +QMP twins, `niche_s_qmp` | **Kill: report as not run** | OQ12 closed on 2026-11-30. Batch explains 0.49–0.74 of the load index. G10 would not have been G1 anyway. |
| D2 NicheGeo-Phys | **Kill** (already) | The gate failed. |
| D3b `xgb_v4mr_stack`, G5 | **Kill** (already not run) | 8–9× the stamped CPU, and its twin gained +0.004. |
| H4 | **Kill** (already not run) | No site or date key. |
| Event-track development run (`events_microbe.py`) | **Continue** before the candidate | Protocol §10.7 requires it, and the candidate would otherwise ship without the B output. |
| NEON freeze candidate → `M3/test` (H-M3 + GEO) | **Continue: first** | It is the pre-registered primary, and nothing more can join it (cap and OQ12). The EA ids freeze needs the frozen models. Expect "not separable at this power" on most targets. |
| H3 `M3E/test` | **Continue** | The best route M3 has. Critical path in §6.6. |
| Test-B (`M3/test_b` + pooled) | **Continue** (late January 2027) | No compute. More events, no new clusters. |
| GAS-3 (dissolved gases) | **Hold.** Run only on the owner's token go-ahead (L5); Test-B only (B11). | It is first-in-class (process targets), but it has 33 sites again: P(label) ≈ 0.02. It is the first item dropped if anything slips. |
| MiCoDa download, cycle-6 #5 | **Kill** (already) | #4 < #3. |

### 6.6 Sequence, compute and ETA (phase 2, if the lead rules go)

| Week | Work | Gate |
|---|---|---|
| 1 (from 2026-12-08) | §3 items 1, 2, 5, 6, 10 (records and rulings). Item 4: GEO scorer, freeze-candidate writer, independent review. The event development run. Fold 18 + merge, then the GEO power file, then the candidate with the not-run list. Item 8: the EA driver and the third guard review. **The round-3 amendment is drafted** (it serves as file 04: R3-A, the `oov_gate` name, and the classifier-genus, WA-PLS and frozen strongest-simple comparators for H3, with OQ8 on the published values). | Lead stamp of the amendment before any R3-A number |
| 2 | Lead FREEZE, then the single `M3/test` look (CPU, about 2 h). The England read stream (7 h, bound 10.5 h, 60 GB floor). G-A1/G-A2 logged. R3-A development (DG-A) only if the gates pass. | G-A1, G-A2, DG-A |
| 3 | EA ids freeze (ICC bound; confirmatory list), label download, count-only script, EA freeze (lead), the single `M3E/test` look. | dev02 §0 rule |
| Late January 2027 | Test-B and the pooled analysis (`M3/test_b`). | `microbe_test_b_report.json` before any prediction |

**Totals:** R3-A ≤ 2 GPU-h; everything else is CPU. CPU ≈ 50–60 h across the three weeks, one heavy job at a time
at ≤ 6 threads. Disk ≤ 0.5 GB new, or up to 5 GB if R3-B goes.

---

## 7. Needs: decisions from the lead or the user

**Lead rulings (today, if possible).**
1. `xgb_clr_tuned` G: re-derive the bound for the unfinished fold 18 and complete it, or report it not run with
   GEO descriptive (§3 item 1).
2. Write the missing stamp row for deviations file 03 (`8bb00f7c…`, §3 item 2).
3. The OQ12 slip: confirm the candidate is written now with the not-run list, and that no new arm joins the NEON
   look.
4. Commission one independent review of the EA guard (`717ee477…`) plus the EA driver, and of the GEO extension of
   `microbe_final.py` and the candidate writer (I-05).
5. Log the D1 gate provenance row from the saved recompute script (§3 item 5); chmod 0444 the five pinned M3 files
   (§3 item 6).
6. **Go / no-go and allocation for R3-A** (≤ 2 GPU-h, ≈ 30 CPU-h). It needs the round-3 amendment
   (`microbe_round3_amendment.md`, which also serves as arch-v2 deviations file 04; §6.1), and that file carries
   three tightenings for H3 itself:
   - (a) the per-head strongest simple baseline frozen at the NEON freeze is added to the England comparators,
     without which no England label meets §15.1;
   - (b) WA-PLS is added;
   - (c) a classifier-genus version of the Warren recipe is added.
7. **OQ8 can now be closed on the published values.** The Warren et al. table prints the optimal RF and XGB
   hyperparameters for nitrate-N and TON (opened today, §4.1). The H3 published comparator therefore uses those
   values for TON, not a reduced search. The other determinands use the authors' script search space and budget.
   This should be written into file 04.
8. **Go / no-go on R3-B (§6.2).** If go, the label-free licence and key checks for LakePulse (PRJEB38100 plus its
   chemistry source), NOMIS (Zenodo 13897903, 6.3 MB) and Lakes380 come first. Any external chemistry is
   downloaded only after the R3-B protocol is stamped.

**User decisions.**
1. **Commit and public push** before any M3 freeze (lead clarification L1). 77 files were uncommitted at the
   review; this blocks the NEON freeze and therefore everything in §6.6.
2. **The NEON token go-ahead** for the GAS-3 download (L5), or drop GAS-3.
3. Any data licence or registration terms for an R3-B network (§6.2).

**Shared code.** R3-A needs none: it uses `sentinel/models/microbe`, its own scripts and the M3 guard constants via
file 04. Coordinate two things:
- the lead's `hazards.py` fix (review W4) must land before the NEON freeze pins the guard's import closure;
- `registry.snapshot_code()` (review W4) is the lead's call.

**Disk.** `df -h /home/bcheng` shows 142 GB free today (floor 60 GB). R3-A adds ≤ 0.5 GB. R3-B stays within the M3
5 GB cap unless §6.2 says otherwise.
