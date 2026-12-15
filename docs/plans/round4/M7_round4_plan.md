# M7 SENTINEL-Lite (`lite`) — Round 4 plan (development only), REVISION 1 for the reviewer's re-check and the lead's stamp

**Written by:** M7 (AI-assisted). Draft 2026-12-14 19:50 EST; **revision 1, 2026-12-14/15**, after the independent
review `docs/preregistration/reviews/lite_round4_plan_review_20261215.md` (PASS WITH FIXES) and **lead ruling 01**
`docs/preregistration/lite_round4_lead_ruling_01_20261215.md` (row `af45a39b4184`). The ruling binds; where this
file and the ruling differ, the ruling wins. Branch `v2-rebuild`.

**What this file is not.** It is not a pre-registration and authorises nothing confirmatory. It reads no FRESH-S
label. It does not re-score or re-read the spent TF25 block: every TF25 number is a registered `lite_r3dec/tf25_*`
row. Nothing here becomes a selection, a FREEZE or a look before the lead stamps the round-4 amendment (P3-1 step 5).

**Changes from the draft (all from ruling 01 / the review).**
- **B1.** C0 is `r3dec_cf` (the F4 selection recorded in `FREEZE_lite_tf25.json`), not `r3dec_cf_mt`. The draft's
  statement that `_mt` was the F4 winner was **wrong**: under F4 the 0.574 difference is inside `_mt`'s 0.769 seed
  range, a tie that goes to the smaller pipeline. `_mt` competes only as a candidate under G3. Every number quoted for
  C0 is corrected.
- **B2.** FRESH-S dropped every water body that overlaps, by the W8 rule, any label source of any arm, teacher,
  anchor or comparator (incl. the Lite-safe KD teacher's training rows). `r4.assert_disjoint` and the audit check it.
  Re-locked (lock 02 supersedes `deb936ea7590`).
- **B3.** FRESH-S is **different in kind** from validation, and the draft said the opposite: its labels are 2–7 d from
  the image (0 % ≤ 1 d; validation is 100 % ≤ 1 d), and ≈ 29 % of its chips are NAIP 2022–23, a cycle no training or
  validation row uses. A development analogue under the same label regime, **VAL-PM7**, is built and used by every
  gate, the selection and the power check. 2022–23 chips stay in the primary; a ≤ 2021 stratum is descriptive.
- **B4.** A3 stays as stamped; before FRESH-S is spent, the binding MDE is recomputed from realised paired variance on
  VAL-PM7, maximised over every claim comparator. If it exceeds 3.5, FRESH-S is descriptive. The Holm family is
  stated (§6.1).
- Test-N-adjacent water bodies **excluded**; chips sharing a NAIP tile+date with labelled chips **dropped**; S1–S4
  and P1 are claim comparators; the anchor alone is a G3 comparator; a LAGOS-style non-image comparator is added; the
  LAGOS-US LANDSAT subset and scope sentence are pre-declared; C0 must pass G3 with no later discretion; caps per arm.

---

## 0. Summary

- **TF25 (spent, descriptive by design; no label):** on Secchi the top nine models sat within 37.9–42.7 MdSA. The
  carrier (`r3dec_cf` INT8 seed 0) was **behind the HydroVision-style DenseNet121 with parity inputs (P3b) on the
  stamped primary estimand** (A2 +1.525 [−6.54, 9.69], `50c9b4f85f46`) and ahead of S5 (−3.819 [−8.73, 0.71],
  `2af9d01c32a1`). On turbidity and TSS an image-free location/season GBM (S3) beat every image model.
- **Diagnosis:** power is binding on Secchi; Lite's image edge over a parity CNN is ≤ ~1.5 MdSA on validation and is
  shared by P3b; turbidity/TSS image skill did not transfer to the TF25 rows; no turbidity/TSS block is powered.
- **Literature (§3):** no published method for 4-band sub-metre aerial imagery → Secchi/turbidity/TSS at unseen water
  bodies; FIC route unchanged. Closest published image methods: HydroVision (DenseNet121) and CyFi; strongest US
  lake-clarity product: LAGOS-US LANDSAT (Landsat RF, lakes ≥ 4 ha, 1984–2020).
- **New unseen block, FRESH-S (lock 02, keys only):** **703 chips, 352 water bodies, stamped-rule planning MDE
  3.357** (≤ 3.5, with little margin). B4 decides whether it can be confirmatory.
- **Dev analogue VAL-PM7:** 894 chips, 193 water bodies, same 2–7-d pm7 label regime.
- **Candidates:** C0 `r3dec_cf` (frozen); `r3dec_cf_mt` (frozen, G3 only); C1 HistLite (multi-year image history,
  the FIC-4 signature); C2 Clay v1.5 foundation-model anchor (screen running on train/val); C3 LakeSet (conditional).
- **Honest outlook, before any round-4 result:** P(FIC Secchi label) ≈ 3–8 %. B4 may well make FRESH-S descriptive
  (TF25-realised widths imply ≈ 4–7 MdSA MDEs against close comparators), and C0's validation edge over the anchor
  alone is ≈ 0.9 per-seed. A C1/C2 arm that clears G3 on both dev sets would lift this to ≈ 8–15 %.

## 1. The TF25 look: who won, where, by how much (registered rows only)

Unchanged from the draft except the C0 identity (the carrier **is** `r3dec_cf`). Primary `test_tf25`; Secchi lake
n = 209 in 167 units; turbidity n = 72 in 54; TSS n = 58 in 46.

| Target | Best (natural MdSA) | Carrier INT8 s0 | Fixed comparators | Note |
|---|---|---|---|---|
| Secchi | `r3dec_cf_mt` 37.929 (`b9b8039eea41`) | 39.588 (`a6a224c24a3f`) | P3b-1e-4 40.597 (`0a81e77ae952`); S5 42.717 (`07197898dfb0`) | P3a-3e-4 39.058; S8-nested anchor 40.131; P2b 40.635; S8 40.739 |
| Turbidity | S3, no imagery, 101.695 (`99a6995061bf`) | 142.688 (`594a96a41974`) | S8 129.465; P3a-3e-4 228.244 | S1 train median 197.755 |
| TSS | S3 79.598 (`2606a85ee3ce`) | 108.297 (`9e29f08aa2fe`) | S8 134.139; P3b 99.914 | S1 105.688 |

Carrier paired (arm − comparator), A2 / natural: Secchi vs S5 −3.819 [−8.73, 0.71] / −3.129 [−7.33, 6.50]; vs P3b
**+1.525 [−6.54, 9.69]** / −1.010 [−8.72, 11.76]; turbidity vs S8 **+18.616** [−53.72, 97.93] / +13.223; TSS vs S8
−86.620 [−169.80, −12.09] (Holm not passed) / −25.842; vs P3b −82.094 / **+8.383**. FIC set (19 comparators, Secchi
A2): carrier behind S11 (+2.43) and P3b (+1.52), CI wholly below 0 against 12 of 19.

`r3dec_cf_mt`'s TF25 result is **not** used to choose anything (B1); it is reported here because it is registered.

## 2. Diagnosis

1. **Power binds on Secchi** (TF25 MDE 4.465 > 3.5; top-nine spread 4.8 points, CI half-widths 5–10).
2. **The image edge over a parity CNN is small and shared.** National validation (per-seed means where a CNN):
   `r3dec_cf` 34.751, `r3dec_cf_mt` 34.177, S8-nested anchor alone 35.623 (`faa5627c287b`), P3b 36.092
   (`3e3ae4cdd305`), S5 36.511 (`41d666b6c7a0`), S8 36.664 (`e726543adc92`). **The strongest non-TabPFN comparator on
   validation is the anchor alone (a GBM stack with no image network)**; C0's edge over it is ≈ 0.87.
3. **Turbidity/TSS image skill did not transfer to TF25** (e.g. P3b turbidity 87.880 → 243.124); radiometric cycle
   shift vs site mix cannot be separated from registered rows.
4. **No powered turbidity/TSS block exists** (Test-N, TF25, FRESH-S has none). They stay descriptive.
5. **A label needs information neither P3b nor the GBM stack has, on a block that can resolve ~2–3 points.**

## 3. Literature (checked 2026-12-14; opened sources tagged [V])

Queries and sources as in the draft (WebSearch 2026-12-14; seven queries, two extended). None returned a method for
4-band sub-metre aerial/drone imagery → Secchi, turbidity or TSS at unseen water bodies.

| Work | Role | Tag |
|---|---|---|
| Deshmukh, Wilchek, Batarseh, *HydroVision*, arXiv:2509.01882 v2 (3 Sep 2025; under review, IEEE J. Oceanic Eng.): fixed USGS RGB cameras, DenseNet121 best, "R2 … 0.89 … CDOM"; no code linked | Closest published image method → P3a/P3b (HydroVision-style, D3 tables) | [V] abstract |
| Dorne, Wetstone, Cerquera, Gupta, *CyFi*, Proc. SciPy 2024, 154–173, doi:10.25080/pdhk7238; MIT | → P2a/P2b (CyFi-style) | [V] README |
| Hanly, Webster, Soranno, *LAGOS-US LANDSAT*, Sci. Data 12:1315 (2025), doi:10.1038/s41597-025-05600-w: Landsat RF, ±7 d Secchi, lakes ≥ 4 ha, 1984–2020; full-data Secchi variance explained 63.7 %, RMSE 1.23, MAPE 22.8 % | Strongest US lake-clarity product; different sensor → pre-declared descriptive subset + scope sentence (§6.3); inspires the LAGOS-style non-image comparator S12 | [V] full text |
| Jiang, Yang, Deng, Zhao, Remote Sens. 18(2):287 (2026), doi:10.3390/rs18020287: water-body split on in-situ Rrs, MdSA 20.9–33.6 %, XGB/RF best | Tree ensembles remain the cross-lake reference on reflectance features | [V] |
| Clay v1.5 (Clay Foundation; Apache-2.0 code and weights; NAIP 4-band in pretraining; 632 M total, 311 M encoder) | C2 encoder | [V] docs + HF API |

**Statement:** no published method exists for Lite's exact task under comparable evaluation; the FIC route of entry 23
§23.1 stands (FIC rule 2). The D12 Scopus/Scholar item is still owed and is done before the amendment stamp
(`docs/novelty_checks/lite_round4_<date>.md`).

## 4. Candidates, configuration caps and matched budgets

Every arm names its information, why a parity GBM cannot use it, and its ablation (A4, FIC 4). Parity is mechanical:
any new input reaches the GBMs (as summary features) and P3b (at its parity head).

| Arm | What | Configs (cap) | Seeds | GPU-h | Parity twins (matched budget) |
|---|---|---|---|---|---|
| **C0** `r3dec_cf` | frozen ANCHOR-Lite, context-free bounded residual on the S6 anchor; INT8 seed 0 carrier | 1 (no fit) | 3 (exist) | ~0.3 (inference) | — (existing comparators) |
| `r3dec_cf_mt` | frozen, S8-nested anchor | 1 (no fit) | 3 (exist) | ~0.3 | — |
| **C1** HistLite | current chip + same-site history from earlier NAIP cycles (median, difference) | ≤ 2 (history depth {up to the 4 most recent earlier years, the 2 most recent}; entry 24 §24.8 binds) | 3 | ≈ 3 + ablation 1.5 | S5-hist, S8-hist (CPU, same features); P3b-hist 3 seeds, same epochs as P3b (≈ 3.6) |
| **C2** Clay anchor | frozen Clay v1.5 embedding (cls / centre) → S11-form screen; if G1 passes: FM residual on the anchor, distilled to ≤ 3 M params | screen 2 forms; then ≤ 2 | 3 | 1.5 + 3 | the GBM on the FM embedding (attribution control) |
| **C3** LakeSet | set encoder over the lake's water chips of the same flight | ≤ 2 | 3 | ≈ 2.5 | GBMs with lake-wide colour stats + HydroLAKES morphometry |

All configurations are counted and registered. **Information each adds that a GBM cannot use:** C0/`_mt` the 0.6 m
within-chip spatial pattern as a bounded correction; C1 the *spatial pattern* of change against the lake's own
history (bottom visibility, macrophytes, shading); C2 a representation learned from ~70 M unlabelled chips; C3 the
whole-lake geometry. Ablations: κ = 0 (anchor alone), history zeroed, FM removed (= C0), set reduced to the site chip.

Imagery-only disclosure per arm: 455 FRESH-S-v1 sites had an SSL-corpus chip within 0.11 km (re-counted for lock 02
in the audit); no arm uses SSL/WaterMAE weights. Clay's external pretraining corpus may contain these lakes'
imagery; it contains no water-quality label.

## 5. The new unseen block: FRESH-S (lock 02)

### 5.1 What it is — and what kind of test it is
Lake/reservoir Secchi chips of the national-2b table in water bodies whose every chip has role `excluded`
(`source2 = pm7_new`): QC-passed WQP Secchi samples **2–7 days** from the NAIP image (median of rule-conforming
samples in ±7 d, the pm7 training construction; none within ±1 d), excluded by the frozen build for location (val/test
25-km blocks) or year (NAIP 2022–23).
- **Held out by water body, not by block:** the remaining water bodies sit in validation-role 25-km blocks (588 chips)
  and, for the 2022–23 year-rule chips, in training blocks (114 chips); none in any test block after exclusion 7.
- **Harder than validation in two ways:** the 2–7-d label gap (more image–label decorrelation; favours location and
  season over the image) and the 2022–23 cycle (≈ 29 % of chips; the regime where image models lost on TF25).
- **Not cross-cycle in the TF25 sense** for the ≤ 2021 chips. The ≤ 2021 stratum is reported, descriptively.

### 5.2 Exclusions (water-body level unless stated)
1. Reserved 729 sonde sites; M1 `sonde_split` test sites; M6 Track-N test stations.
2. Water bodies holding a site whose M2 orbit-v3 role is test.
3. Water bodies with a site equal to, sharing a HydroLAKES id with, or ≤ 2 km from any TF25 locked site of any stratum.
4. Water bodies ≤ 2 km from a P2 lock site.
5. Water bodies in a 4-state test-role 25-km block (spent Test-A geography).
6. **B2:** water bodies with a site overlapping, by the W8 rule (same site id, ≤ 2 km, same lake by the Orbit 500-m
   rule or the HydroLAKES id), **any label source**: national-2b sites of every labelled role, P2 lock sites, and the
   training rows of every Lite-safe teacher (`teacher_litesafe_national`, `teacher_litesafe` `seen_points`), whose
   outputs reach the KD warm-start checkpoints, S8, the S8-nested anchor and P3b's KD head.
7. **Test-N adjacency:** water bodies in a test-role 25-km block of the national-1, -2 or -2b split (Test-N stays a
   pristine independent future test).
8. **Chip level:** chips sharing a NAIP item (DOQQ + flight date) with any labelled national-2b chip or P2 chip.

### 5.3 Counts (lock 02; keys only; registered row in §5.4)

| Set | Chips | Water bodies | Effective (row-weighted) | Stamped-rule MDE (icc 1.0) |
|---|---|---|---|---|
| **FRESH-S primary** | **703** | **352** | 211.5 | **3.357** (natural-effective 4.332) |
| ≤ 2021 stratum (descriptive) | 502 | 247 | 152.2 | 4.008 |
| outside every 4-state block (sensitivity) | 458 | 233 | 132.6 | 4.127 |
| LAGOS-US LANDSAT subset (HydroLAKES id, sample ≤ 2020-12-31) | 390 | 187 | 111.7 | 4.606 |
| **VAL-PM7 dev analogue** | 894 | 193 | 82.3 | (4.534; development) |

Lock 02: row `fa0e3d415404`, `lite_r4_fresh_lock_02.json` sha256 `b7fdad85…f3b0112` (0444). Audit 02: row
`077969367fd3`, `label_side_clean = 1` (0 label-source overlaps by W8 over 546 sites; 0 shared tile+date chips;
train/val and VAL-PM7 disjoint; imagery-only: 229 of 546 sites within 0.11 km of an SSL-corpus chip). Exclusion
steps (chips / units after each): 2,361 / 1,010 → (1) same → (2) 1,899 / 827 → (3) 1,657 / 747 → (4) same → (5)
1,379 / 623 → (6, B2: 98 water bodies; 195 sites by same id 145, ≤ 2 km 185, same lake 164) 1,048 / 525 → (7, Test-N
adjacency: 161) 744 / 364 → (8, 41 chips) 703 / 352.

### 5.4 Lock 02 and audit 02
- `scripts/data/build_lite_r4_fresh_lock.py lock` → `docs/preregistration/lite_r4_fresh_lock_02.json` (0444),
  `processed/naip_matchups/lite_r4_fresh/keys_locked_02.parquet` and `dev_valpm7_02.parquet` (0444); registry
  `lite_r4/fresh_lock`, `supersedes = deb936ea7590`; `label_values_read: false`.
- `… audit` → `lite_r4/fresh_audit` (`supersedes = b36f78f47166`): split roles, registry scan, every label source (W8),
  train/val and VAL-PM7 disjointness, 0 shared tile+date chips, imagery-only overlaps.
- **VAL-PM7** (B3a): pm7 `excluded` lake-Secchi chips in water bodies whose non-excluded chips are all `val`/`val_n`;
  minus reserved sites, M2 test-role water bodies, W8 overlap with *training* label sources, chips sharing a NAIP item
  with a training chip, and anything ≤ 2 km of FRESH-S. Its labels may be read (development).

### 5.5 Estimand (unchanged from entry 23)
A2 macro over water bodies (primary) + natural row-weighted beside it, same sign required; cluster bootstrap over
water bodies, B = 10,000; one-sided p; committed effect 3.5. A2 is kept because it was stamped before TF25; TF25
favoured P3b on A2, and switching would be a forking path. The natural estimand need only share the sign (its MDE
does not bind). **Pre-declared numerical rule:** every prediction is clipped to the Secchi label bounds
[0.05, 30] m before scoring, for every model; a unit with a non-finite prediction for any model counts as a loss for
the arm in A2.

## 6. Comparators and the claim family

### 6.1 Route and Holm family (B4)
- Route: **FIC** (entry 23 §23.1; FIC rule 2). Target: **Secchi only**; turbidity and TSS are **explicitly dropped
  from the family** (descriptive, no powered block).
- **Comparator set for the FIC claim (21):** the carrier (INT8 seed 0 of the selected arm) against each of
  P1 ×3 (Kloiber linear, log, log-water), P2a, P2b, P3a-1e-4, P3a-3e-4, P3b-1e-4, P3b-3e-4, S1, S2, S3, S4, S5, S6, S7,
  S8, S9, S11, **the selected arm's own anchor alone** (S6 for `r3dec_cf`, which is already S6; the S8-nested anchor
  for `_mt`), and **S12 LAGOS-style** (below). S11 is kept although it is an attribution control (F3b), because the
  TF25 FIC set included it; this can only make the bar harder.
- A matched baseline-only ensemble (log-mean of S5, S8, P3b-1e-4, the anchor) joins only if an ensemble carrier is
  credited (not planned).
- **Multiplicity — what the stamped text fixes (lead instruction of 2026-12-15: follow the stamped structure).**
  - `sota_campaign.md` l.20–24: "a paired CI that excludes 0 against both the strongest published method and the
    strongest simple baseline; Holm correction" — it does not say what Holm spans.
  - Entry 23 §23.7(a) and part 2 F3(a): "Per target, 'both strongest' (published + simple), with Holm across targets";
    §23.8: "Holm across targets; the CI must exclude 0".
  - **But the stamped implementation counts the two fixed comparators inside the Holm family:** D23-17 (accepted,
    row `ec531484497c`, `lite_tf25_lead_acceptance_d23_17_18_20261208.md` item 1): "Holm stays at 6 tests", i.e.
    3 targets × {simple, published}; deviations R8: "the carrier's Holm family is 6 again"; the stamped planning
    factor `tf25.MDE_FACTOR = 1.65` is "(z one-sided Holm-6 2.39 + z power-0.80 0.84) / 1.96".
  - **The FIC set (every applicable baseline) was run as an intersection-union test:** the TF25 look
    (`lite_tf25_look.py:568–572`) applies Holm per comparator *across targets* only
    (`fam[("carrier_fic", a, b)][t]`), so no correction across the FIC comparators.
  - α = 0.05 one-sided per hypothesis (`tf25_stats.py`, "one-sided p … Holm over a declared family").
  - **Round-4 family, following that structure with Secchi as the only target and the carrier as the only arm:**
    (i) the two fixed comparators {S5, P3b-1e-4} form a Holm family of 2 (1 target × 2), as in D23-17's
    target × fixed-pair construction; (ii) each other FIC comparator is an IUT component tested at α = 0.05 one-sided
    (Holm across targets of a 1-target family = no correction). Turbidity and TSS are out of the family by declaration.
  - This differs from the lead's reading in one place: the stamped text puts the **two fixed comparators inside Holm**.
    I follow the stamped text (Holm-2 for S5 and P3b; z 1.960 as the conservative bound of Holm-2's step-down) and
    flag it for the lead.
- **B4 binding power check (before FRESH-S is spent):** on VAL-PM7, compute the carrier's paired A2 SE against every
  comparator of the set (cluster bootstrap over its 193 water bodies), scale to FRESH-S units (× √(193 / 352)), and take
  MDE_c = (z_c + 0.842) · SE_c with **z_c = 1.960 for S5 and P3b-1e-4 (Holm-2) and z_c = 1.645 for every other
  comparator (IUT component at α = 0.05)**. The binding MDE is **max over c**. If it exceeds 3.5, FRESH-S is
  descriptive. The earlier proposal (Bonferroni over 21, z 2.823) is withdrawn: it multiplies over IUT components,
  which the stamped structure does not.

### 6.2 The set (identical FRESH-S chips; frozen code; fixed hyper-parameters)
- **Published-style:** P3a (both rates, every run reported), P3b (both rates), P2a/P2b (D3 tables).
- **Simple:** S1–S9 (S10 TabPFN excluded, N-2/N-3; the N-3 sentence goes in every label text), the anchor alone.
- **S12 LAGOS-style non-image GBM (new, pre-declared before any round-4 result):** frozen `GBM_PARAMS`, seeds 0–2,
  on lat, lon, DOY, year, HydroLAKES morphometry (lake area, shoreline length, depth avg, volume, residence time,
  elevation, watershed area) and NLCD land-cover fractions in a 1.5-km buffer of the site (the nearest NLCD release
  year), fitted on the national-2b training rows. Data: HydroLAKES (already local) and NLCD (licence and size checked
  before download, ≤ 1 GB on `/shared/data03`). If NLCD cannot be obtained, S12 runs on morphometry alone and says so.
- **Parity twins** as in §4.

### 6.3 LAGOS-US LANDSAT (pre-declared, descriptive, reported whatever the result)
- Subset: FRESH-S chips with a HydroLAKES id and sample date ≤ 2020-12-31: **390 chips, 187 water bodies** (lock 02; HydroLAKES ≥ 10 ha ⊂ LAGOS's ≥ 4 ha).
- Comparator: the published per-lake predictions (EDI, doi:10.6073/pasta/128700feb3bbc3ffe5800e7b232bd81f) matched
  within its own 7-d window; licence checked before download.
- **Scope sentence, fixed now:** if Lite does not beat LAGOS-US LANDSAT on this subset (A2 point estimate), every
  claim text says that Lite's value is for single-date sub-metre aerial imagery and for lakes below LAGOS's 4-ha floor,
  **not** "the first to estimate Secchi at these lakes".

## 7. Development protocol (P3-1)
1. Lock 02 + audit 02 before any round-4 fit (done in order; §5.4).
2. Code pin `lite_r4_codepin_NN.json` (`scripts/train/lite_r4_codepin.py`, `pre_review = true`); every dev row names
   its sha256.
3. Dev data: national-2b `train` (∪ `train_p2`) for fitting; **national validation (±1 d) and VAL-PM7 (2–7 d)** for
   every comparison. FRESH-S, Test-N, `test_time_n`, `test_p2` and every TF25 stratum are never loaded by a dev job.
4. Selection: F4 per-seed mean, seed range reported, fence first — on **both** dev sets (an arm must win on both).
5. Backlog: `docs/plans/round4/M7_results_backlog.md` (registry ids only).

## 8. Gates (one fence for every arm, C0 included; no later discretion)

| Gate | Test | On failure |
|---|---|---|
| G0 | lock 02 + clean audit 02 registered before any round-4 fit | no fit |
| G1 (C2 screen) | national-val Secchi ≤ min{S5, S8, P3b, anchor alone} − 2.0 | C2 killed |
| G2 (C1 data) | ≥ 70 % of val, VAL-PM7 and FRESH-S units have ≥ 1 earlier cycle (label-free, test-covariate-informed — listed as such) | C1 descriptive |
| **G3 fence** | per-seed mean Secchi beats **each of** P3b-1e-4, S5, S8, the anchor alone, S12 and the arm's parity twin by ≥ 2.0 on national val **and** by ≥ 2.0 on VAL-PM7; every seed better | not carried to the freeze |
| G4 ablation | removing the new information costs ≥ 1.0 on both dev sets | credited to parity, not to the signature |
| B4 | binding realised MDE (§6.1) ≤ 3.5 | FRESH-S descriptive; no label |
| G5 | lead stamp of the round-4 amendment + code review passed | no FREEZE, no look |

**C0 must pass G3 like every arm.** On present validation numbers C0 fails G3 (edge over the anchor alone ≈ 0.87;
over P3b 1.34), so unless VAL-PM7 shows otherwise, C0 is not carried. If no arm passes G3, FRESH-S stays reserved and
unread.

## 9. Compute, disk and energy
| Item | GPU-h | CPU | Disk (`/shared/data03/bcheng/lite_r4`) |
|---|---|---|---|
| Lock 02 + audit 02 | 0 | < 1 h | < 10 MB |
| VAL-PM7 scoring of C0, `_mt` and every comparator (inference + GBM refits) | ≈ 1.0 | ≈ 3 h | 0.2 GB |
| C2 screen (Clay embed + S11 form) | 1.0 | 2 h | 5.2 GB weights + 0.1 GB |
| C2 residual + distillation (if G1) | 3.0 | — | 0.2 GB |
| S12 data (HydroLAKES local; NLCD) + fits | 0 | 3 h | ≤ 1 GB |
| C1 history extraction + fits + P3b-hist | 8.1 | 15–20 h network | ≤ 4.5 GB |
| C3 (conditional) | 2.5 | 1 h | 0.3 GB |
| FRESH-S look (after stamp) | ≤ 1.0 | 2 h | 0.2 GB |
| **Total** | **≤ 16.6** | **≈ 30 h** | **≤ 11.5 GB** (all off `/`) |

GPUs only through `sentinel/core/gpu.py` with an explicit list and `--min-free-mb`; never GPU 2; ≤ 2 h segments.
CPU 4 threads, nice 10; new lanes only at 1-min load < 60, stop above 80. All writes stop if `/` < 65 GB. Energy
≈ 16.6 GPU-h × 250 W ≈ 4 kWh plus ≈ 30 CPU-h.

## 10. Statistical power, honestly
- Stamped rule: 352 units → MDE 3.357 (A2; stamped Holm-6 factor 1.65). Under the round-4 structure (§6.1) the
  factor would be (1.960 + 0.842)/1.96 = 1.43 for S5/P3b and 1.27 for the IUT comparators, i.e. ≈ 2.91 and 2.58 at
  the same h; B4 replaces these with realised VAL-PM7 variances, which the review expects to be larger than the stamped
  h implies.
- The review's TF25-realised check (half-width 8.1 vs P3b at 167 units) scaled to 352 units gives an MDE well above
  3.5 against P3b. If VAL-PM7 confirms that, FRESH-S is descriptive under B4, and that is the expected outcome for C0.
- P(label) ≈ 3–8 % now; ≈ 8–15 % only if a C1/C2 arm clears G3 on both dev sets and B4 passes.

## 11. Open items for the lead
1. Rule on the multiplicity structure (§6.1): the stamped text puts the two fixed comparators in Holm (D23-17, Holm-6), so I propose Holm-2 for {S5, P3b} and α = 0.05 IUT components for the other 19; and confirm the 21-comparator set (S11 included).
2. S12's NLCD download (≤ 1 GB, `/shared/data03`), after the licence is opened.
3. LAGOS-US LANDSAT EDI download (≤ 0.5 GB), after the licence is opened.
4. Code review of `r4.py`, the lock/audit script, the code-pin script and `lite_r4_fm_screen.py`.

## 12. Order of work
1. Lock 02 + audit 02 → backlog. 2. Code pin 01. 3. C2 screen on train/val (GPU 9 / idle cards). 4. VAL-PM7 scoring
of C0, `_mt` and every comparator → G3 for C0/`_mt` and the B4 power check. 5. S12. 6. C1 build and fits; C3 if its
condition holds. 7. Selection once (F4, both dev sets) → amendment → review → stamp → FREEZE → one look (or FRESH-S stays
reserved).
