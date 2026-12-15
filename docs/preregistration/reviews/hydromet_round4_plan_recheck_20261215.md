# Re-check: M6 SENTINEL-Hydro round-4 plan, revision 1 + U-1 ruling (against lead ruling 01 and the review)

**Reviewer:** the same independent review agent (AI) that wrote `hydromet_round4_plan_review_20261215.md`. This
file adds to that review, which is 0444 under the lead's stamp. Read-only re-check; this is the only file written.
**Date:** 2026-12-14, evening EST (file dated 20261215 as instructed).

**Final objects (sha256 verified today):**

| Object | sha256 | Row |
|---|---|---|
| `docs/plans/round4/M6_round4_plan.md` (634 lines; rev. 1 + U-1 ruling) | `d9cc189d2c36063b0c9452cde865ca975c26bb4ff5bc69c77ed3827723cd4420` | — |
| `docs/plans/round4/M6_round4_plan_draft0_reviewed.md` (unchanged) | `84be011f682c76f99eb4a9b0ca819f68db1fb47e58a2d254d920b5e7d55d48b3` | — |
| `hydromet_round4_lead_ruling_01_20261215.md` | `173562fd…6f0` | `f6183235f81a` |
| `hydromet_round4_code_pins_v2.json` (0444, 100 files) | `74dcf0534a739c97b9025fa2c72bc1f54886f0e7690915f04f58616226ea9bd9` | `e150551dea07` (supersedes `9d7a1c5334f5`) |
| `hydromet_round4_code_pins_v3.json` (0444, 101 files) | `ba48b98883428adb70684a0c4ef815916b2b9a735bda2db5940fdd75c58df092` | `b9cdfd85dcfd` (supersedes `e150551dea07`) |
| `hydromet_round4_u1_lock.json` (0444) | `2f834fa9e8f8112571bd6c2ea5163638bd27f9fd9f9f64da269881760df7616d` | `f2195f5a0fc6` |
| `scripts/data/hydromet_r4_u1_lock.py` | `2f2b057c…25b3` (pinned in v3) | — |
| `docs/plans/round4/M6_round4_dev_log.md` (R4-D1 … R4-D6) | `05f2a4cc…d00d` | — |

**Rules kept:** no England file (T-E, EA-val, `raw/uk_ea`, `ea_wq_sonde`) opened or listed; no U-1 or U-2 label,
observation or forcing file opened (U-1 checks below read only split keys and pool key columns); no GPU; CPU at
`nice 15`, 4 threads; tests run with caches off from the scratchpad; no registry row written.

---

## Verdict: **PASS WITH FIXES (minor; none blocks S2/S3; items F-1 to F-3 go into the text before the stamp)**

Every blocking item of the review and every L-item of ruling 01 is implemented, in text and in pinned code, and the
code does what the text says. The U-1 lock read no label value. Incident R4-D5 left nothing behind. What remains is
executability detail in the new U-1 veto, one R-SDc inconsistency, and a lane robustness point.

---

## 1. Ruling 01 / review items, item by item

| Item | Where (final plan) | Status | Evidence |
|---|---|---|---|
| **C-5** R-SDc mandatory, escape struck | §4 lines ~408–411; §6 "R-SDc's failure blocks the look"; §7 comparator list | **Done** | "If R-SDc cannot be run, no England look is taken without a lead ruling" |
| **C-1/C-2** X-EW; bar (1 − m) × min(X-STACK, X-EW) | §4 ensemble controls; §5 G-S (i), (ii); K2-R4 | **Done** | G-S (i) J_T^nest ≤ (1 − m)·min(…); (ii) per endpoint below G1c **and** X-EW; K2-R4 3-seed mean < (1 − m)·min(…) |
| **C-4** matched seeds | §4, §5 Stage K, K2-R4, §6 (≈115 core-h G family, 3.6 GPU-h R-TDc) | **Done** | 3-seed means vs 3-seed means; every-seed rule vs G1c(s) and min(X-STACK(s), X-EW(s)); Pc/Pc-Q declared deterministic, drift measured by L-4 |
| **A-1** nested selection among A1/A2/A3 | §5 "Selection among configurations" | **Done** | choice on the other five folds, J_T^nest gates |
| **A-2** margin from S2 optimism | §5 "Margin" | **Done** | m = max(0.02, δ_G1c / J_T(G1c, K2)), written into plan and amendment from S2 rows **before S4** |
| **A-3** "screening" naming; unused cell | §5 "Naming"; §2A | **Done** (U-1 ruled in; §3 below) | |
| **C-3** X-STACK / X-EW for England | §4 | **Done** | weights fitted once per seed on all six folds' held-out predictions, applied unchanged to full-pool members |
| **C-6** R-SDc spec + deviations (a)–(i) | §4 | **Done, one inconsistency** | see F-2 |
| **C-8/C-9** X-KNN; G2c precedent | §4 attribution controls; §3 R4-A; §5 G-S (iv); §7 | **Done** | same n_d donors, same weights, same nested (k, j) exclusion; prior lowered 0.3 → 0.2 |
| **L-1** per-fold calibration + label test | §3; `donor_phys.calibrate_fold` | **Done, verified** | §2 below |
| **L-2** region-j offset | §3; `donor_phys.nested_predict:107` | **Done, verified** | §2 below |
| **L-3** n_donors and donor distance | `nested_predict` returns `n_donors`, `median_donor_dist`; `predict` writes them per fold | **Done** | |
| **L-4** 1e-4 °C tolerance | §3; `scripts/train/hydromet_r4_donor_phys.py` `check` (`tol = 1e-4`, PASS iff max\|Δ\| ≤ tol on both endpoints in every fold; failure is a deviation before S4) | **Done** | `check` is not in the lane queue yet (F-5) |
| **L-5** nested Q̂ for A3 | §3 A3 | **Done** (own pinned entry before S4, or A3 does not run) | |
| **L-6** n_d symbol | §3 | **Done** | |
| **R4-D rank reason** | §3 R4-D (a)–(d); rule-4 order available "before Stage K" if the lead prefers | **Done** | |
| **R0-a, R0-b**, pins, `--dry` logged | dev log R4-D2 correction, R4-D3, R4-D4; pin v2 | **Done** | |
| **Lit-1** Feigl co-authors | §2 row 4 | **Done** | |

## 2. Code verification (pin v2/v3)

- **Hashes.** All 100 files of v2 and all files of v3 (`$DATA`/`$RUNS` paths resolved to
  `~/STOCKHOLM/sentinel_data` / `sentinel_runs`) match today. Registration script sha `e08d3953…` matches both rows.
  v3 differs from v2 only by `scripts/data/hydromet_r4_u1_lock.py` (supersede reason and file count 100 → 101).
- **L-1** (`r4/donor_phys.py:36-53`). `calibrate_fold` calibrates only `fit_idx ∪ es_idx` candidates (≥ 365 obs), and
  **raises** if any of them lies in region k (`:44-45`), the round-3 Pc candidate set
  (`baselines.py:417-418`). `nested_predict` refuses a calibration of another fold or one that contains a region-k
  location (`:90-91`). No fold-k job reads a region-k label.
- **L-2** (`:106-107`). For region j ≠ k: donors `good & dreg != j`, offset `dadm_offset_by_month` over
  `trn[reg[trn] != j]`. Scored region: all good donors, offset over fit + ES: identical to round-3 Pc.
- **Tests** (`tests/test_hydromet_r4_donor_phys.py`, 4; `tests/test_hydromet_r4_stack.py`, 2;
  `tests/test_hydromet_r4_diag.py`, 4): **10 of 10 pass** (scratch, caches off). The donor tests now go through the
  whole path `calibrate_fold → nested_predict`: region-k label perturbation gives bit-identical params, Tw and
  7-DADMax (`:53-64`); region-j perturbation leaves region j's Tw **and** 7-DADMax bit-identical and moves region j′'s
  (`:67-77`). This closes the gap my scratch check found (the +3 °C on R1 previously moved R1's 7-DADMax by 1.86 °C).
- **Stack solver** (`r4/stack.py`). NNLS on the Cholesky factor of X′X/n with a weighted sum-to-one row, then
  renormalised: a penalty method, so exact only up to the penalty, but tested against a brute-force simplex grid
  (`test_hydromet_r4_stack.py:12-22`). Acceptable. It replaces SLSQP, which failed on the unscaled Gram matrix
  (dev log R4-D3); that failure also explains why no S2 number was printed (the print is after the stack).
- **F-4 (medium).** The pinned S2 script computes and registers **X-STACK and nested G1c only**; it does not compute
  X-EW (`hydromet_r4_stack_s2.py:4-15, 185-190`), although plan §5 S2 says "X-STACK and X-EW at seed 0". The seed-0
  X-EW figures already exist (diag record `diag_k2.json`, `avg_g1c_pcq`, per endpoint; pooled row `5f526a3f68f5`),
  so nothing is lost; but the plan should name that record as the seed-0 X-EW source, and the S4 gate script must
  compute X-EW per endpoint on the same cells under a pin.

## 3. U-1 (keys-only lock and the ruling)

**The lock read no label value: verified.**
- `scripts/data/hydromet_r4_u1_lock.py:50-79` opens exactly three files: `sonde_split.json` (keys `basin_group`,
  `embargo_days`, `notes`, `seed`, `site_role`, `time_blocks`: no value data), `hydromet_track_r_folds.json`
  (`fold_of`), and the pool's `locations.parquet` with `columns=["site", "keep"]` (column projection). It imports
  only `sentinel.core.paths`, `r4.pins` and the registry. No label, forcing, observation or prediction path appears.
- The lock content is keys only: 564 `{site, basin_group, fold}` records, the train-block dates
  (2007-10-01 … 2021-09-30), embargo 42, counts. `label_values_read: false`, and row `f2195f5a0fc6` repeats it.
- Independent recount from keys: 564 test-role sites in `sonde_split.json`; the lock's site set equals it exactly;
  fold counts R1 119, R2 132, R3 225, R4 47, R5 19, R6 5, none 17 (match the plan and the row).
- **Overlap checks are real, not vacuous.** The pool's ids are in the split's format (1,712 pool ids match train-role
  split ids), and 0 test-role ids are in the pool, also after stripping any `AGENCY-` prefix. From the pool's key
  columns (`site, kind, basin_group, keep`): **0 of the 5,313 kept pool locations** (1,625 sonde, 429 lever USGS,
  3,259 grab) share any of U-1's 42 basin groups. So U-1 sits in HUC4 groups with no training location of any kind.

**Caveats (i)–(iii): assessment.** As a **veto-only** gate (§2A "can only veto, never confirm"), U-1 is acceptable:
- (i) Spent test block of the same sites (M6/test, WY2024–25). Site offsets are 43–50 % of error (plan §1.1) and
  persist across years, so anyone who studied M6/test per-site residuals knows something about U-1. Nothing in round 4
  claims to use them, and the round-4 diagnosis uses only LORO-dev. Acceptable for a veto; it would not be acceptable as
  confirmation.
- (ii) M1's EW-v2 fitted climatologies on these labels for its own targets; no M6 model or decision uses them. Fine.
- (iii) Imbalance: R3 is 40 % of U-1 (the region where donors win, D58), R6 is 1 %. U-1's mix differs from LORO-dev's
  (R6 is LORO-dev's largest region), so it tests a different regional weighting. A veto on a pooled J_T is the right
  use; the 17 no-fold sites are excluded (§2A).

**Required for U-1 (text, before the stamp):**
- **F-1 (high).** U-1 bar requires R4-A below **X-KNN** "at matched seeds: 3-seed means" (§2A), but Stage K (§5)
  does not run X-KNN at seeds 1–2 (S4 has X-KNN at seed 0 only). Either add X-KNN seeds 1–2 to Stage K (~40 core-h)
  or state that U-1 compares X-KNN at seed 0. Also note the asymmetry with G-S (iv), where losing to X-KNN only
  removes physics wording but U-1 makes it a hard veto. Stricter, so not bar-lowering, but §5 should say so, since a
  candidate promoted "without physics wording" is then certain to be stopped at U-1.
- **F-3 (high; before Stage K).** U-1 needs predictions from **the same fitted fold models** that produce the K2-R4
  numbers. Round-3 G1c fold boosters are not persisted (`$RUNS/hydromet/round3/loro/g1c/R1_northeast/s0` holds
  `cand/`, `cache/`, `pred_scored.npz`, progress files; no model), unlike R-TDc (`model.pt`). State that every Stage K
  fit (all seeds, all comparators, R4-A, X-KNN) predicts the U-1 sites in the same run, writes those predictions (no
  labels needed) to a sha-hashed file sealed before the single U-1 scoring, and that seed-0 comparators are refitted
  for U-1 only if the refit reproduces their K2 predictions within a stated tolerance. Also say which X-STACK weights
  apply on U-1 (the fold-k cross-fitted weights) and that X-EW uses the seed-matched G1c.

## 4. Remaining fixes

- **F-2 (medium; before any R-SDc fit).** The epoch definition contradicts itself. Plan §4 (f): steps = 100 ×
  (training windows **of the paper's design** ÷ 48), "fixed from the paper's counts". `M6_round4_rsdc_fidelity.md:40-41`:
  100 × (training windows **computed from our pool** ÷ 48). These differ by an order of magnitude or more (our pool is
  about 5,300 locations × 14 years vs the paper's 270 basins × 6 years). The plan's version is the defensible one (same
  number of gradient steps as published); write the exact step count and its arithmetic (e.g. whether the 20 %
  internal-validation basins are excluded: 216 vs 270 basins) into the amendment and correct the working note.
- **F-5 (low-medium; lane).** `$RUNS/hydromet/round4/launch/r4_lane.sh` stops jobs by PID at load > 80 and retries
  them. `calibrate` and `predict` skip when their output exists (`hydromet_r4_donor_phys.py`, calibrate `out.exists()`
  → return 0; predict `out.exists()` → continue) and write with `np.savez` straight to the final path. A kill during
  or just after the write leaves a truncated `.npz` (fails loudly later) or a calibration without its
  `calib_<fold>_info.json` (silent provenance gap). Write to a temp name and `os.replace`, and treat a missing info
  file as "not done". The S2 `--register` path writes the record before the rows; a kill between them leaves a record
  without rows, which the retry refuses (loud, acceptable). Also add the L-4 `check --register` to the queue after
  `predict`, since S4 needs its result.
- **F-6 (low).** Plan §8 "Records" lists v1 and v2 only; add v3 (`b9cdfd85dcfd`) and the U-1 lock
  (`f2195f5a0fc6`, `2f834fa9…`).

## 5. Incident R4-D5 (launch at load 89)

- **What the record says:** S2 `--register` and the S3 queue were started at load1 89 (rule: start only below 60;
  stop above 80), and stopped by PID within about 15 s.
- **Verified nothing was written:** `$RUNS/hydromet/round4/` holds only `diag/` and `launch/`; no `s2/` and no
  `donor_phys/` (the calibrate path creates `donor_phys/` right after `verify_entry`, before loading the pool, so the
  job died before that point, and before any GPU take, which happens after the pool load); `/shared/data03/bcheng/
  sentinel_r4/hydromet/` is empty; `launch/s2_register.out` and `s3_calib_R1_northeast.out` are empty;
  `s3_calib.log` has one "start R1_northeast" line. Registry: **0** rows `M6R4/s2` or `M6R4/donor_phys`; `M6R4/*` = 90
  (89 diag + 1 U-1 lock).
- **Current state:** lane PID 945053 (`r4_lane.sh a q_s2s3.txt`) is waiting; load1 was 73–76 during this re-check,
  so it has correctly not started anything.
- **Assessment:** a rule breach (starting above the stop threshold), self-reported, contained, with no data or result
  effect. The load-gated lane is the right remedy. No further action beyond F-5.

## 6. Bar check against `sota_campaign.md` (delta since the review)

Nothing lowered. Relative to the review, the bars are now: matched seeds (round-3 amendment §6:367), 2 % or more over
the stricter ensemble (round-3 K2-C2), nested selection, R-SDc mandatory, and an extra U-1 veto. The England look is
still single, frozen, hardened, and not released by this plan (§9). England stays unseen.

## 7. Fixes, ranked

| # | Severity | Fix | Before |
|---|---|---|---|
| F-1 | High | X-KNN seeds 1–2 in Stage K (or define U-1's X-KNN comparison at seed 0); say that the U-1 X-KNN veto overrides G-S (iv)'s "without physics wording" route | stamp |
| F-3 | High | U-1 predictions made by the Stage K fits themselves, sealed by sha before the single scoring; refit tolerance for unpersisted seed-0 G1c-family fold models; X-STACK/X-EW definition on U-1 | stamp (text), Stage K (code) |
| F-2 | Medium | One epoch definition (the paper's step count), exact number written; fix the fidelity note | stamp / R-SDc fit |
| F-4 | Medium | Name the seed-0 X-EW source (diag record `avg_g1c_pcq`, row `5f526a3f68f5`); compute X-EW per endpoint in the pinned S4 gate script | S4 |
| F-5 | Low-medium | Atomic writes and info-file completeness in `calibrate`/`predict`; queue the L-4 `check --register` | S3 completion |
| F-6 | Low | §8 lists v3 and the U-1 lock | stamp |

**Verdict: PASS WITH FIXES.** The stamp can proceed once F-1, F-2, F-3 and F-6 are written into the amendment text.
S2 and S3 may continue under P3-1 as ruled; F-5 should be applied before the lane reaches the calibration jobs.
