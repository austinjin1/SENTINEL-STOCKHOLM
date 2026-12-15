# Independent review: M7 SENTINEL-Lite round-4 plan (`docs/plans/round4/M7_round4_plan.md`)

**Reviewer:** independent agent (AI-assisted). I did not write the plan. Review date 2026-12-14/15 EST. Branch `v2-rebuild`.
**Scope:** read-only review of the plan, the build code and the registry. This file is the only one I wrote.
**Data discipline:** I read only key and presence columns of FRESH-S (`naip_chip_id, site_id, lat, lon, state,
site_class, naip_item_id, naip_date, naip_year, sample_date, n_secchi, national2b_wb, hylak_id, source2,
version_source`). I read no `y_*`, `cens_*` or `lim_*` value of any FRESH-S, val, test or excluded chip. To check that
`n_secchi` is a valid presence proxy, I read `y_secchi`/`cens_secchi` *presence* on **train-role rows only**.
CPU only, nice 15, 4 threads. Scratch scripts are in this session's scratchpad. No registry row was written.

**Verdict: PASS WITH FIXES.** FRESH-S is a real, label-clean, keys-locked block. The planning counts and the
stamped-rule MDE reproduce exactly. Five things must be fixed before the lock is used or any round-4 fit is run;
four of them are blocking (B1–B4 in §6):

1. **C0 is not the F4-selected arm.** The plan's claim that `r3dec_cf_mt` is the F4 winner is false. Choosing it
   is TF25-informed.
2. **The FRESH-S labels entered a model Lite consumes.** The KD teacher trained on WQP rows at 95 FRESH-S water
   bodies, and that teacher feeds S8, the S8-nested anchor (C0) and KD.
3. **FRESH-S is different in kind from validation.** 100 % of its labels are 2–7 days from the image, against
   0 % in validation. 22 % of its chips are from a NAIP cycle (2022–23) that no training or validation row uses.
   The plan states the opposite.
4. **The stamped MDE is met only on paper.** The rule is optimistic against the closest comparator, P3b, by
   roughly 1.6–2.7×, judged from registered TF25 CI widths.
5. **A lead ruling is needed on Test-N geography.** 202 units sit in national test blocks that hold the
   never-looked-at Test-N.

---

## 1. Is FRESH-S genuinely unseen?

### 1.1 What `excluded` means (verified from code)

- **Membership.** All 2,361 fresh lake-Secchi chips (and all 1,379 primary chips) are `source2 = pm7_new`,
  `version_source = national_pm7`. I joined the keys of `labels_national2b.parquet`.
- **Which rules exclude them.** These chips get roles from `sentinel/models/lite/national2.py:96-119`, rules 1–4
  in the docstring, l.8-16. `sentinel/models/litev2/labels2b.py:283-331` applies the same rules to the 2b-added
  chips. Only `train` or `excluded` is possible (`national2.py:138`).
- **Why they are excluded.** They are **not** excluded for lacking a label. Each holds a QC-passed WQP Secchi
  label inside ±7 d. They were excluded for **location or year**. In the primary set:

| Primary chips (1,379) by the 25-km block role of their water body | NAIP ≤ 2021 | NAIP 2022–23 | Total |
|---|---|---|---|
| val block (4-state, national-1 or national-2 unseen-block draw) | 694 | 128 | 822 |
| test block (national-1 or national-2 unseen-block draw; 4-state test blocks already removed by exclusion 5) | 375 | 57 | 432 |
| train block (excluded **only** by the year rule) | 0 | 124 | 124 |
| unresolved in my reconstruction | 1 | 0 | 1 |

  Units by block role: val 338, test 202, train 82.
- **How the label is defined.** The label is the median of every rule-conforming Secchi sample within ±7 d of the
  NAIP date (`lite/data.py:98-104`; window in `scripts/data/build_naip_matchups_window.py:116-118`). It is the same
  construction as the pm7 training rows, so no new window is introduced.

### 1.2 Label-side leakage: clean in the Lite tables, but **not clean through the KD teacher** (blocking, B2)

**Verified clean:**
- No FRESH-S chip has a non-excluded role in any split. Audit row `b36f78f47166`: 0 locked non-excluded in
  4-state, national, national-2 and national-2b.
- No FRESH-S site holds a non-excluded chip. I checked: 0.
- No FRESH-S chip shares a `hylak_id` with any train or val chip (0 / 0).
- Minimum distance from a FRESH-S site to the nearest site of each role: train 2.08 km, val/val_n 2.03 km,
  test_n/test_time_n 2.03 km, test/test_time 2.11 km. The plan's "> 2 km" claim holds.
- No Lite registry row scores on `excluded` or "fresh". My own scan agrees with the audit. The three rows that
  mention `excluded` (`6bebe3649244`, `a7349f26339f`, `68dfce1e2a72`) are counts only.
- On train rows, `n_secchi > 0` ⇔ `y_secchi` present (9,371 / 9,371; 0 discordant), so the counts are exact.
- For evaluation rows, S8 uses GBM-predicted teacher columns, not teacher values (`litev2/tabular.py:312-343`).

**Not clean: the KD teacher.**
- **What it is.** The teacher is `teacher_targets_litesafe_national2` (`litev2/harness.py:36,83`). It is the M2
  SatWQ-Net recipe retrained by M7 "without rows overlapping Lite val/test/test_time sites". The overlap check was
  run against the **national-1** split (`scripts/train/lite_teacher_targets.py:1-15,61-75`).
- **Why it misses FRESH-S.** The pm7 sites postdate national-1, so they were never checked.
- **The project already recorded the overlap.** The project's own W8 report
  (`sentinel_runs/lite/teacher_targets_litesafe_national2/report.json`, `w8_overlap.excluded`) lists **864
  same-site-id and 410 overlapping water bodies** for the `excluded` role.
- **Overlap with the locked primary block** (teacher `seen_points.parquet`, the project's own W8 criteria):

| Overlap measure | Count |
|---|---|
| FRESH-S sites with the same site id as a teacher training point | 145 of 999 |
| FRESH-S sites within 2 km of a teacher training point | 185 |
| Water bodies affected | **95 of 623** |
| Chips affected | **328 of 1,379** |

- **Where the teacher goes.** It enters S8 and the S8-nested anchor through `tmu_*` on training rows
  (`tabular.py:306-343`; `r3dec.py:70-105`). That makes it part of C0 (`r3dec_cf_mt`), the S8 comparator and
  every KD arm.
- **Why it matters.** The path is second-order: the teacher learned from FRESH-S labels, and its outputs on
  *training* chips shape Lite. That contradicts the plan's "never … in any fit … in any workstream" standard. It
  is also exactly the overlap the project refused for its own test roles (`assert_teacher_disjoint`).
- **Audit gaps.** The plan's §5.4 audit (`build_lite_r4_fresh_lock.py`) and `r4.assert_disjoint`
  (`litev2/r4.py:135-151`) do not check teacher `seen_points`. Registry row `b36f78f47166` therefore reports
  `label_side_clean: true` while this overlap exists.

### 1.3 Spatial and temporal separation, and image sharing

**Distance to the nearest national-2b train site** (site level):

| Set | Median km | p10 km | ≤ 5 km | ≤ 10 km |
|---|---|---|---|---|
| val ∪ val_n (lake Secchi) | 10.9 | 3.7 | 19.4 % | 45.4 % |
| **FRESH-S primary** | 17.9 | 6.2 | 7.0 % | 25.2 % |
| FRESH-S, train-block stratum | 9.7 | 3.0 | 23.3 % | 51.7 % |
| Test-N (lake Secchi) | 23.2 | 10.8 | 2.9 % | 7.9 % |

- **Spatially easier than Test-N.** FRESH-S is held out by water body, not by block. The 124 year-rule chips sit
  inside train blocks.
- **Same DOQQ as labelled rows.** 13 FRESH-S chips share a NAIP item (DOQQ, same flight date) with a train chip,
  33 with a val chip and 19 with a test-role chip. The 50 DOQQ scene statistics are GBM features
  (`tabular.py:7-9, 37-39`), so a shared DOQQ amounts to a same-image, same-date neighbour. The count is small,
  but it is leakage-adjacent: exclude these chips or report them as a stratum.
- **Imagery-only overlap** is disclosed in `b36f78f47166`: 455 FRESH-S sites lie within 0.11 km of the WaterMAE
  SSL corpus. The corpus excluded only national-1 `excluded` sites (`scripts/data/build_naip_ssl_corpus.py:49-50`).
  This matters only for arms that use WaterMAE, or a NAIP-pretrained foundation model (C2). It is not label
  leakage; disclose it per arm.

### 1.4 The label window makes FRESH-S *different in kind*, and the plan says the opposite (blocking, B3)

Image-to-sample gap (|nearest sample date − NAIP date|, keys only):

| Set | n | 0–1 d | 2–3 d | 4–5 d | 6–7 d |
|---|---|---|---|---|---|
| **FRESH-S primary** | 1,379 | **0 %** | 486 | 436 | 457 |
| val ∪ val_n (all gates, F4, MDE reference h) | 1,310 | **100 %** | 0 | 0 | 0 |
| Test-N | 301 | 100 % | 0 | 0 | 0 |
| train, national-1 part | 2,951 | 100 % | 0 | 0 | 0 |
| train, pm7 part | 4,930 | 0 % | 1,911 | 1,632 | 1,387 |

NAIP year: train and validation are 2010–2021 only. FRESH-S has **309 chips (22 %) from 2022–23**.

- **The plan's claims are wrong.** §5.1 (l.208-211) says "the label construction is the training construction"
  and "within the training imagery cycles, not a new cycle". Both are only partly true.
- **The labels are a pure 2–7-day-offset regime**, which no development set contains. That makes the test
  **harder**: there is more image–label decorrelation and a higher MdSA floor. It also **favours
  location/season information over the image**: same-day image cues weaken, while seasonal priors do not. Two
  consequences follow.
  - Validation edges, and the gates G1/G3/G4, may not transfer.
  - The MDE reference h, from ±1-d validation, is likely too small (see §2).
- **The 2022–23 chips are a cross-cycle sub-task.** That is the regime in which every image model lost on TF25
  (§2.3 of the plan).
- **A dev analogue already exists, and the plan does not use it.** There are **1,244 pm7 `excluded` lake-Secchi
  chips in val-only water bodies** (275 units; 203 from 2022–23). Their water bodies are development water bodies,
  so reading their labels spends nothing. Call them VAL-PM7. They let the gates and h be measured under FRESH-S's
  own label regime.

## 2. Power claim (MDE 2.524)

- **Reproduction.** I rebuilt §5.3 from keys alone, using `r4.read_keys` / `r4.fresh_secchi_lake` and the
  exclusions as in the plan. Every row matches exactly:

| Step | Chips | Sites | Units | Effective | Planning MDE |
|---|---|---|---|---|---|
| Fresh lake Secchi | 2,361 | 1,615 | 1,010 | 538.5 | — |
| After exclusion 2 (M2 test role) | 1,899 | — | 827 | — | — |
| After exclusion 3 (TF25) | 1,657 | — | 747 | — | — |
| **Primary** | **1,379** | **999** | **623** | **324.79** | **2.5236** |
| Sensitivity | 1,011 | — | 472 | — | 2.8993 |

  Registered lock row `deb936ea7590` has the same values.
- **Method.** It is the stamped rule `MDE = 1.65·h·√(n_eff,ref / units)` (`litev2/tf25.py:57-63, 91-94`;
  entry 23 §23.2, `lite_round3_amendment.md:76-82`). It uses raw units, exactly as TF25 did (199 units → 4.465).
- **Counts only.** `r4.read_keys` refuses value columns (`r4.py:65-72`). The lock script reads key columns only,
  and `label_values_read: false` is set.
- **Power formula.** §10's Φ(3.23·δ/2.52 − 2.39) is arithmetically right: 0.57 / 0.79 / 0.32.

**The stamped rule is correctly applied, but it is optimistic for this comparison** (a substantive concern for
the lead, not a computation error):

- **Where h comes from.** The reference h = 3.98 is from row `c1a2d428364e`: a *natural-MdSA* student-vs-S4
  (weak RGBN GBM) paired CI on ±1-d validation, 470 groups, n_eff 92. It is not an A2 CI against a close
  competitor.
- **What TF25 showed.** At TF25's 167 scored units the rule predicts a half-width of 3.98·√(92/167) = 2.95. The
  registered TF25 A2 half-widths were:
  - **8.1** vs P3b (`50c9b4f85f46`);
  - **4.7** vs S5 (`2af9d01c32a1`);
  - natural vs P3b **10.2** (`c99b50df969c`).
- **What that implies for FRESH-S.** Scaled to 623 units, the TF25-realised width gives an MDE of about **6.9**
  vs P3b and about **4.0** vs S5. Both exceed the committed 3.5. TF25 is cross-cycle, so this overstates FRESH-S
  somewhat. But FRESH-S's own 2–7-d regime and 22 % cross-cycle chips push the same way.
- **What the plan claims, and what is actually shown.** The plan says (§0, §5.5) that this is "the first Lite
  block whose Secchi cell can be confirmatory". Formally that is true under A3. Substantively it is unproven. Do
  **not** change A3 after the fact. But re-estimate h on VAL-PM7, or report the TF25-realised check, before the
  lead decides to spend FRESH-S.
- **The natural estimand.** With effective 324.8 units, the same formula gives 3.495, which is at the committed
  effect. The plan needs only the same sign on natural (l.256-257, 274-275), so this does not bind. Say so
  explicitly.
- **The Holm family is not stated** (l.257). Entry 23's factor 1.65 assumes Holm-6 (3 targets × 2). Round 4 has
  Secchi only, with every applicable FIC baseline. Pre-declare the family; dropping turbidity and TSS from it
  must be explicit.

## 3. Comparators and the FIC framing

- **Kept.** The HydroVision-style DenseNet121 (P3a, both rates; P3b parity) and the CyFi-style P2a/P2b are kept,
  with fixed hyper-parameters (§6.2). Not weakened. S11 as an attribution control was already stamped before
  TF25 (`lite_round3_amendment.md:149,221`), so that is not a new demotion.
- **Ambiguity: "floor references".** §6.2 calls S1–S4 and P1 "floor references", but under FIC 3 (§6.1 and entry
  23 l.35) the bar is *every applicable baseline*. S3, the location–season GBM, is the model that won turbidity
  and TSS on TF25. State that S1–S4 and P1 stay in the FIC Holm family. Lite beat them widely on TF25 Secchi
  (e.g. vs S3 A2 −23.2, `641d8d0d8de5`), so this costs no power.
- **Strongest simple baseline on validation.**
  - The S8-nested anchor alone (35.623, `faa5627c287b`) beats S5 (36.511), S8 (36.664) and P3b (36.092). It is
    the strongest non-TabPFN baseline on validation. Question (a) of §6.2 should be answered **yes, applicable**;
    it is a GBM stack with no image network.
  - The C0 edge over it is only ≈ 1.2 (`_mt` 34.422 vs 35.623; 1.45 on `_mt`'s per-seed mean), and 0.87 for the
    per-seed mean of `r3dec_cf` (34.751).
  - TabPFN (S10, 34.646, `0675c6c5e811`) is excluded by the user's ruling
    (`LEAD_RULING_NO_TABPFN_20261208_rev1.md` N-2). The N-3 sentence must appear in any label text.
- **Missing strongest non-image comparator for lake clarity.** The LAGOS literature that the plan cites uses lake
  morphometry and landscape covariates. Neither S3 nor S5 has HydroLAKES depth/area/residence time or watershed
  land cover; the plan gives them to GBMs only under C3. Add a pre-declared "LAGOS-style" non-image GBM (location
  + season + HydroLAKES morphometry + land cover) as an applicable simple baseline **before** any round-4 result.
- **FIC honesty with LAGOS-US LANDSAT.**
  - The FIC claim is true only for the sensor class "single-date 4-band sub-metre aerial imagery".
  - LAGOS-US LANDSAT predicts Secchi for lakes ≥ 4 ha up to 2020. Among primary FRESH-S, **1,129 / 1,379 chips
    (485 / 623 units) have a HydroLAKES id** (≥ 10 ha), and 826 of those chips are dated ≤ 2020. Most of
    FRESH-S is therefore inside LAGOS-US LANDSAT's coverage.
  - Keeping LAGOS descriptive is defensible: it is a different sensor, and its training data may include these
    WQP rows, which favours it. But pre-declare three things now, keys-only:
    1. the subset counts;
    2. that the comparison is reported whatever the result;
    3. the scope sentence. If Lite does not beat LAGOS-US LANDSAT on the overlap, the claim must say Lite's
       value is for lakes < 4 ha and for single-date sub-metre imagery, not "first to estimate Secchi at these
       lakes".
- **Not verified by me.** I did not open the four papers in §3. Their [V] tags are M7's. The D12
  Scopus/Scholar novelty item is still owed, as the plan itself says (l.122-124).

## 4. Gates, label rule and adaptivity

- **B1: C0 is chosen using TF25.** Verified from `docs/preregistration/FREEZE_lite_tf25.json`,
  `selection_entry23_s23_9`.
  - **What the stamped F4 rule picked.** Under F4 (entry 23 §23.9, `lite_round3_amendment.md:246-252`), the
    selected arm was **`r3dec_cf`**, not `r3dec_cf_mt` (`"selected": "r3dec_cf"`, `"reason": "tie within the
    larger seed range -> the smaller pipeline"`).
  - **The same holds on Secchi alone.** `r3dec_cf_mt` per-seed mean 34.177 (range 0.769) vs `r3dec_cf` 34.751
    (range 0.593): the difference of 0.574 is less than 0.769, so it is a tie, which goes to the smaller pipeline,
    `r3dec_cf`.
  - **Which arm won TF25.** `r3dec_cf_mt` was the best TF25 Secchi scorer (37.929, `b9b8039eea41`, against the
    carrier's 39.588).
  - **So the plan's statement is false.** §4 C0 (l.150-152) says "Under that rule `r3dec_cf_mt` is already the
    best counted arm". Promoting `_mt` is a TF25-informed choice. That breaks `sota_campaign.md` rule 1 (a spent
    block is never used for tuning) and the plan's own l.187.
  - **Fix.** C0 = the frozen F4 selection, `r3dec_cf` INT8 seed 0, or any arm re-selected by F4 on validation /
    VAL-PM7 alone. `r3dec_cf_mt` may compete only as a round-4 candidate under G3, like C1–C3.
  - **Also correct §0, §4 and §10**, which quote `_mt`'s validation edge.
- **C0 is exempt from the fence that binds C1–C3.**
  - G3 requires ≥ 2.0 over each fixed comparator. `_mt`'s per-seed edge over P3b is 1.92, and `r3dec_cf`'s is
    1.34. Both fail.
  - §8 (l.320-322) nevertheless lets C0 go to the look at the lead's later discretion.
  - This is not label-bar lowering: the label rule (CI excluding 0 against every applicable baseline, Holm, every
    seed, committed 3.5 for A3) matches `sota_campaign.md:20-24` and entry 23. It is still an unpinned decision
    taken after the development results.
  - Pre-declare now whether a G3-failing C0 is eligible. Also add the anchor-alone and S8 to G3's comparator set.
- **Dev-gate thresholds.** G1/G3 at 2.0 and G4 at 1.0 are screens, and the plan says so (l.319-320). I accept
  them as such.
- **Configuration caps.** Caps per arm (`sota_campaign.md` rule 6) are not stated for C1/C2/C3; only GPU-h is.
  Add configuration counts per arm and matched budgets for the parity twins (P3b-hist, S5-hist, S8-hist).
- **Label-free decisions on test covariates.** G2 and the C3 condition use FRESH-S coverage counts. This is
  label-free, so acceptable, but list it as a test-covariate-informed decision.
- **Test-N geography.** 202 primary units (432 chips) lie in national **test** blocks next to Test-N, which has
  never been looked at (`docs/plans/round3/M7_round3_plan.md:67`).
  - A FRESH-S look leaks performance information about that geography into any later Test-N claim.
  - The lead must rule. Either:
    - drop test-block water bodies: 365 units, MDE 3.30 after the B2 fix;
    - or declare Test-N subordinate to FRESH-S.
- **Process note.** `lite_r4/fresh_lock` (`deb936ea7590`) and `fresh_audit` (`b36f78f47166`) were registered at
  00:55 UTC on 2026-12-15. That is before this review and before any stamp. `r4.py` and the lock script are not
  yet code-reviewed. The lock is keys-only, so nothing is spent, but a superseding lock is needed after the fixes.
- **Minor.**
  - §0 l.36-37 says "1,010 water bodies that no Lite model has ever … scored". TF25's `test_tf25` stratum
    includes excluded-only water bodies (`tf25.py:266-275`), and 80 water bodies were dropped by exclusion 3. The
    final block is fine; reword the sentence.
  - The registered TF25 A2 rows show absurd values for diverged comparators (e.g. `9dd86ab8af7a` −1.2e25). Before
    the FRESH-S look, pre-declare prediction clipping to the label bounds (0.05–30 m), or an A2 rule for
    non-finite or diverged units.

## 5. Option table (keys only; stamped MDE rule)

| Definition | Chips | Units | Effective | MDE |
|---|---|---|---|---|
| Plan primary (locked) | 1,379 | 623 | 324.8 | 2.524 |
| **A:** minus teacher-overlap water bodies (B2) | 1,051 | 528 | 311.1 | **2.741** |
| **B:** A minus national test-block water bodies | 745 | 365 | 214.7 | 3.297 |
| C: B with NAIP ≤ 2021 only | 536 | 256 | 157.0 | 3.937 (fails A3) |

Strata of the plan primary, all descriptive:

| Stratum | Units | MDE |
|---|---|---|
| val-block | 338 | 3.43 |
| test-block | 202 | 4.43 |
| train-block (2022–23) | 82 | 6.96 |
| 2022–23 stratum of A | 181 | 4.68 |

## 6. Required fixes, ranked

1. **B1 (blocking): C0.** Replace `r3dec_cf_mt` with the F4-selected `r3dec_cf`, or re-select by F4 on validation
   alone and write the rule out. Correct §0, §4 C0, §10 and every number quoted for C0.
2. **B2 (blocking): teacher overlap.**
   - Drop the 95 water bodies whose sites match the KD teacher's `seen_points` by the project's W8 rule (same
     site, ≤ 2 km, same lake), giving option A (MDE 2.741).
   - Add this check to the audit and to `r4.assert_disjoint`.
   - Re-lock: a new `lite_r4/fresh_lock` that supersedes `deb936ea7590`.
   - Apply the same check to any C2 foundation model with public training labels, if it has any.
3. **B3 (blocking): label regime.**
   - Correct §5.1: the labels are 2–7 d, 0 % ≤ 1 d; 22 % of chips are 2022–23 cross-cycle.
   - Build VAL-PM7 (1,244 chips, 275 units) as a development set. Run G1/G3/G4 and the F4 check on it alongside
     ±1-d validation.
   - Pre-declare whether the 2022–23 chips are primary or a descriptive stratum.
4. **B4 (blocking, a lead decision): power realism.** Before spending FRESH-S, report a power check from a
   realised variance: VAL-PM7 paired A2 half-widths against P3b, S5 and the anchor-alone, or the TF25-realised
   widths. Keep A3 as stamped. State the Holm family explicitly.
5. **Test-N geography.** The lead must rule: exclude test-block water bodies (option B, MDE 3.30), or subordinate
   Test-N.
6. **Comparators.**
   - Confirm S1–S4 and P1 are in the FIC family.
   - Answer (a) yes: the anchor-alone is applicable, and include it in G3.
   - Add a pre-declared LAGOS-style non-image morphometry/landscape GBM.
   - Include the N-3 TabPFN sentence.
7. **LAGOS-US LANDSAT.** Pre-declare, keys-only, the subset (≈ 485 units with a HydroLAKES id; ≤ 2020) and the
   scope sentence, reported whatever the result.
8. **Gate consistency.** One fence for all arms; C0's eligibility decided now. State configuration caps per arm
   and matched budgets for the parity twins.
9. **Shared DOQQs.** Exclude, or stratify, the up to 65 FRESH-S chips that share a NAIP item with any labelled
   non-excluded chip: 13 train, 33 val, 19 test.
10. **Minor.** Reword §0 "never scored". Pre-declare clipping or the A2 divergence rule. Per-arm SSL/FM imagery
    disclosure. Code review of `r4.py` and `build_lite_r4_fresh_lock.py` before the superseding lock.

**What is solid:**
- FRESH-S has no label-side overlap with any Lite split, cache or registry row.
- The exclusions are applied conservatively at water-body level and reproduce exactly.
- The lock is keys-only.
- The stamped A2 estimand is kept, rather than switched to the one TF25 favoured.
- Turbidity and TSS are honestly given no label route.
