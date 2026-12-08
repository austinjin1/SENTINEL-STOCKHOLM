# M7 SENTINEL-Lite: RESULTS.md backlog (A9), draft for the lead to merge

**Written:** 2026-12-07 by M7 (AI-assisted), under `LEAD_RULINGS_ROUND3_20261207.md` A9 and part 2 F8 (review W1,
W2g, W3).

**Rules followed:**
- Every number is the value of the registry row whose id follows it, rounded as shown. Every id was re-read from
  `results/registry.jsonl` on 2026-12-07.
- **No new number is introduced.**
- Numbers that have no registry row are named as such and given no value.
- Entries are written for RESULTS.md's running commentary, in date order. The lead edits RESULTS.md.

---

## B-1. 2026-11-13: SENTINEL-Lite architecture round v2 (VALIDATION only; no label)

> **2026-11-13 — M7 SENTINEL-Lite architecture round v2, VALIDATION only (`litev2_val_national`,
> `lite_val_national2b`, `litev2_val_p2`; record = entry 20, `lite_arch_v2_round_record_20261113.md`, lead row
> `eac1d713648f`; stamp `5879088974eb`). No configuration earned the frozen §8a label.**
> - **Selection.** Rule S, applied once, selected slot 8 (A1, the context-complete student without an anchor).
>   Secchi MdSA 37.624 (`7f34436f2129`), turbidity 93.822 (`8cb132b05407`), TSS 77.802 (`52f321a9a51c`).
>   Validation rows: Secchi n = 1,310 lake chips; turbidity n = 597; TSS n = 451.
> - **The selected arm fails the H1 Secchi fence** against 8 of 26 applicable baselines on point estimates. The
>   strongest is S10 TabPFN, 34.646 (`0675c6c5e811`).
> - **Slot 7, ANCHOR-Lite** (cross-fitted GBM anchor + bounded CNN residual): Secchi 35.702 (`4e9e16572c0e`),
>   turbidity 97.757 (`fbe34abaa457`), TSS 97.393 (`2097cc231ef1`). Its anchor alone (S6): Secchi 36.517
>   (`8f2aa0c7c3db`).
> - **Honest frame (entry 20.5), carried with every Lite number:** a context-aware GBM on RGB+NIR scores 36.511 on
>   Secchi (`dfbd4e66ca9c`). That is within 0.81 of the best counted architecture and ahead of the selected one.
> - **Ablations** (uncounted, unselectable, no label):
>   - A3, context removed from the residual: Secchi 34.307 (`54d26101d704`), turbidity 80.389 (`9ddcc4e02ff8`),
>     `val_p2` FNU 137.309 (`43f9f9b4ddbe`, descriptive);
>   - slot 7 on `val_p2`: 283.492 (`daf7bb0e03ce`);
>   - the no-KD twins moved every target by less than the parent's CI half-width (`ea05e445c190`,
>     `474d7e88b1b8`). KD is indistinguishable from nothing.
> - **Comparators** (same rows):
>   - colour GBM (GBM-RGBN): 46.740 / 112.293 / 102.365 (`d882e58fe100` / `50741018fe5e` / `9d7cfb00c01c`);
>   - HydroVision-style DenseNet121 with parity inputs (lr 1e-4): 36.092 / 87.880 / 78.064 (`3e3ae4cdd305` /
>     `e4f764123be4` / `afbf6a22414f`);
>   - S8 multi-target GBM: turbidity 84.333 (`93e3c739c1d4`).
> - **Compute:** 24.38 of 45 GPU-h (entry 20.9; no registry row).

## B-2. 2026-11-14: the entry-21/22 round (VALIDATION only; no label; a measurement-validity finding)

> **2026-11-14 — M7 SENTINEL-Lite round 3 (entries 21–22; prereg row `250e45e7dbb0`; code state `1d18b529baad`),
> VALIDATION only. No label.**
> - **The arm.** `context_free`, ANCHOR-Lite with no context in the residual and KD weight 0.
>   - Secchi 35.2285 [30.63, 39.61] (`98d9b92e7cb4`): **fails the Secchi fence**, behind S10 TabPFN at 34.6463
>     (`0675c6c5e811`).
>   - Turbidity **79.7730** (`5886c189d3ef`): the best of any arm or comparator in either round.
>   - TSS 94.6302 (`a588aeb71ddb`); `val_p2` FNU 150.7204 (`0afc75d1222d`, descriptive).
> - **`gate_context_free` was not run.** Its premise was not established.
> - **Finding.** Re-ranking by per-seed mean instead of the 3-seed ensemble changes six of nine positions. The
>   ensembling step moves Secchi by up to about 1.5 points, against a median ranking gap of about 0.3. The unit was
>   not changed retroactively (lead stamp of entry 22).
> - **No registry row yet** for the per-seed values quoted in entry 22 (seed values and seed means of `context_free`
>   and A3). They come from run summaries. Phase 2 registers them from the saved per-seed predictions (a W3-type
>   gap); until then RESULTS.md quotes no per-seed value.

*Note added 2026-12-08 01:18 EST (B-2 above is unchanged): **superseded by B-6** for the per-seed values of
`context_free`, which are now registered (B-6 lists the rows). The per-seed values of A3 still have no registry row.*

## B-3. Correction to the 2026-11-09 Test-A entry: the red-edge sentence (review W2g)

> **2026-12-07 — Correction to the 2026-11-09 M7 Test-A entry.**
> - The sentence "Red-edge gap on the same Test-A chips: S2 teacher Secchi 36.2 vs NAIP student 48.9" compares two
>   different model classes and sensors. It is **withdrawn as a red-edge measurement.**
> - The teacher value is registered: 36.201, n = 321 (`b41eab495b6c`).
> - The same-chip NAIP student value and the same-chip NAIP GBM values found by the review have **no registry row
>   yet**.
> - Phase 2 registers them, descriptive and post-hoc, from the sealed Test-A predictions (lead ruling F8: never a
>   re-claim). Any future red-edge statement uses the same model class and the same sensor on validation rows.

## B-4. Numbers in the Test-A entry that have no registry row (review W3)

> - "Glint fails robustness: seed-0 Secchi 53.1 → 86.1 at 25% glint" and the same-chip student value come from
>   `test_look/test_results.json`. That file is mode 664 and is not hashed in `SCORED.json`.
> - Until phase 2 registers them from that artefact by a saved script, RESULTS.md should mark them "not in the
>   registry (pending)".
> - The 4-state verdict itself is registered and unchanged:
>   - H-G6 = 0 (`3f11f8e287cc`);
>   - Secchi vs GBM-RGBN +10.214 [4.448, 14.207] (`27c2036143e5`);
>   - vs band-ratio +0.216 [−5.969, 4.453] (`69544796d20b`);
>   - H2 +1.551 [−1.740, 3.505] (`956bba98c8b9`).

## B-5. 2026-12-07: project Round 3 (Dec) status for M7 (no result)

> - The plan is `docs/plans/round3/M7_round3_plan.md`; the lead's rulings are in part 2 §F.
> - Block TF25 (NAIP 2024–25, unseen water bodies) is being built on imagery and keys only. Labels are unread until
>   M7's sealed look.
> - No validation number exists on any new arm.
> - The TF25 lock is registry row `acf5544ed650` (`lite_r3dec/tf25_lock`), with value 4,692 locked (site, item,
>   target) pairs. Its primary Secchi cell is **descriptive under A3**; the counts are in the row's `extra`.

*Note added 2026-12-08 01:18 EST (B-5 above is unchanged): **superseded by B-6**. Validation numbers now exist for
the new arms, and TF25's label-free eligibility counts are registered.*

## B-6. 2026-12-08: project Round 3 (Dec), M7 descriptive development results (VALIDATION only; no label)

*Written 2026-12-08 01:24 EST by M7 under the rules at the top of this file: every number is the value of the registry row
whose id follows it (or of the named field of that row's `extra`), re-read from `results/registry.jsonl` today.*

> **2026-12-08 — M7 SENTINEL-Lite, project Round 3 (entry 23, stamp row `fd1847aa7d3f`). VALIDATION only,
> pre-review (P3-1) and descriptive (L1). There is no label route this round, and nothing here is final before the
> `litev2` review passes.**
> - **TF25.**
>   - 4,692 (site, item, target) pairs locked (`acf5544ed650`).
>   - 1,783 chips pass label-free eligibility (`97a71ffa3d85`).
>   - Its primary Secchi cell holds 195 water bodies, with a planning MDE of 4.511 at icc 1.0 against the committed
>     3.5 (same row, `extra`).
>   - **TF25 labels are unread.** The look has not been requested: the lead's instruction of 2026-12-08 is not to
>     request it yet, and the decision is pending.
>   - A planning projection for pooling TF25 with a 2026 block is `f61669e2825a`: a 2026 block would have to add
>     129 water bodies.
> - **Per-seed rows of `context_free` are now registered** (this supersedes part of B-2). National validation:
>   - Secchi 34.470 / 35.062 / 34.721 (`a5ccf0cf25e7`, `0b6103b4e0b1`, `5836f9a42465`);
>   - turbidity 83.185 / 86.577 / 81.069 (`8d03d377b138`, `27b776e1e7ed`, `7ac8bc8e34c5`);
>   - TSS 94.821 / 89.750 / 93.535 (`f8fede40b0e7`, `773928d2bba9`, `ad0945503c77`);
>   - the per-seed means, 34.751 / 83.610 / 92.702, are in `extra.per_seed_mean_r3dec_cf` of `a74ee48d9633`,
>     `9767b279c3d8` and `1a2dbc8c1ca6`.
> - **`r3dec_cf_mt`** (ANCHOR-Lite with the S8 nested cross-fitted anchor):
>   - ensemble: Secchi 34.422 (`b9a893b6217a`), turbidity 86.660 (`19819ab871b5`), TSS 88.327 (`d0d046d2ecf1`);
>   - per-seed means, in the same rows' `extra`: 34.177 / 87.077 / 87.198;
>   - its anchor alone: 35.623 / 86.416 / 86.312 (`faa5627c287b`, `2336e2334937`, `f463fb01ad65`);
>   - for reference, S10 TabPFN on Secchi is 34.646 (`0675c6c5e811`).
> - **WaterMAE** (colour-preserving masked pretraining, then the `context_free` recipe):
>   - **Gate 1 passed:** held-out masked-MSE ratio 0.271 (`94e9a2150403`). Chunk 2's row `1647817c5eaa`
>     re-measures the same weights (D23-9).
>   - **Gate 2 failed, 0 of 3 targets** (`fed27a7e7f1d`). WaterMAE's per-seed mean minus `r3dec_cf`'s:
>     Secchi +0.581 (`a74ee48d9633`), turbidity +0.877 (`9767b279c3d8`), TSS +1.916 (`1a2dbc8c1ca6`).
>   - **A negative result.** The arm is not carried to the look (§23.5).
>   - Ensemble: 34.821 / 80.943 / 91.996 (`7d1a55cf72c9`, `f5de9504e40c`, `6247872e3543`).
>   - **Parity control:**
>     - the stamped form (a GBM on the 16 SSL components only, CPU embedding): Secchi 60.664
>       (`a4c130e33020`), turbidity 119.860 (`9a795160f617`), TSS 116.799 (`e438bb45c7a5`); `val_p2` FNU 188.635
>       (`55b4b445bf36`);
>     - the 98-feature version refitted on the same CPU embedding (`extra` of `f3285e63178b`): 37.426 / 100.694 /
>       103.196. That refit missed its GPU-embedding rows on the turbidity cells and on chl-a (D23-10);
>     - the 98-feature version as first run (D23-8): 37.426 / 102.409 / 103.196 (`6b92e236fa1c`, `414d30f7fd96`,
>       `5dfdae12b77b`);
>     - for scale, on Secchi: S1 train median 100.967 (`18d0629989d8`) and S4 colour GBM 46.740 (`50d8d89af564`).
> - **`val_p2` FNU (descriptive):**
>   - `context_free` per seed: 141.829 / 137.798 / 164.018 (`ff7144f76bd8`, `cc1335a9ae0c`, `13cd1e5bb961`);
>   - `r3dec_cf_mt`: 134.685 (`11ec6e6c314c`);
>   - WaterMAE: 151.559 (`11bd436746a8`).
> - **L3 reproductions, at the original 6 threads:**
>   - the tabular comparators reproduce on 52 of 52 required cells, max |diff| 0.0 (`0eea1273dd82`);
>   - S10 TabPFN reproduces with max |diff| 0.0 (`c40c231f05eb`).
> - **Code and deviations:**
>   - pre-review code pins 01–10 (`lite_r3dec/code_pin`; the latest is `89650062a9f1`);
>   - deviations D23-1 to D23-10 are in `docs/preregistration/lite_round3_deviations.md`.
> - **Compute:** GPU hours are logged in `logs/training_runs.jsonl` and have no registry row.
