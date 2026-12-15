# SENTINEL-Lite (M7), entry 24: round-4 amendment — DRAFT for the reviewer's confirmation and the lead's stamp

*Written 2026-12-14/15 EST by M7 (AI-assisted). Carries `docs/plans/round4/M7_round4_plan.md` (rev. 1) as corrected by
lead ruling 01 (`lite_round4_lead_ruling_01_20261215.md`, row `af45a39b4184`) and lead ruling 02
(`lite_round4_lead_ruling_02_20261215.md`, row `94859ee60225`). Where they differ, the rulings bind, then this file,
then the plan. Nothing here is confirmatory before the lead's stamp row exists (P3-1 step 5).*

**State at writing.** No FRESH-S label value has been read. No round-4 fit has touched FRESH-S. Development rows
exist only for C2 (killed, §24.6), the C1 history plan (`472aba1b65e7`, label-free) and the VAL-PM7 prediction pass
(`37201c2aba94`, predictions only, no score). Code pin 04 (row `20c0f319df37`, `lite_r4_codepin_04.json`, sha256
`9f41056d…44b6`) is the current pin. It adds the re-check scorer fixes to pin 03 (row `fea7e768fd47`: `r4hist.py`,
the history script and the VAL-PM7 development scorer).

## 24.1 Route, target and the honest frame

- **Route: First-in-class (FIC)**, unchanged from entry 23 §23.1 (FIC rule 2). The round-4 web searches of
  2026-12-14 (plan §3) found no published method for 4-band sub-metre aerial imagery → Secchi at unseen water bodies.
  The D12 check is filed as `docs/novelty_checks/lite_round4_20261215.md`.
  - **Scopus and Google Scholar could not be searched from this host.** Scopus needs a subscription this host does
    not have; Google Scholar returned HTTP 403 to automated access; the Semantic Scholar API returned HTTP 429
    (rate-limited without a key).
  - The search instead used OpenAlex, Crossref and arXiv (all queries listed in that file), plus general web search.
    This is a disclosed substitution, which the lead intends to accept subject to the reviewer.
  - It found no prior method for the task. After the reviewer's re-check, it adds the reviewer's queries; opens
    EGU26-8119 [V] and QAA-RGB (record opened; its abstract only via a search snippet, the publisher page returning
    HTTP 403); and narrows the scope.
- **FIC scope sentence (binding):** "the first *learned* Secchi estimator from single-date 4-band sub-metre aerial
  DN imagery (NAIP type, no atmospheric correction), evaluated at water bodies unseen in training".
  - Named neighbouring classes: RGB-reflectance algorithms for metre-scale satellites (QAA-RGB); metre-scale
    PlanetScope learning including KD (EGU26-8119); multispectral UAV; ground/fixed cameras (HydroColor,
    HydroVision); historical aerial photography; the Landsat lake-clarity product (LAGOS-US LANDSAT).
- **Target: Secchi only.** Turbidity and TSS are out of the claim family: FRESH-S holds none of their rows and no
  powered block exists. They are reported descriptively on validation only.
- **Closest published methods** (applicable baselines, re-implemented under the D3 tables): HydroVision-style
  DenseNet121 (P3a, P3b; Deshmukh et al., arXiv:2509.01882) and CyFi-style GBMs (P2a, P2b; Dorne et al., SciPy 2024).
- **N-3 sentence, in every label text:** "Comparisons are against the published methods for this task and the
  stamped baselines; TabPFN, a general-purpose tabular model not used for this task, was excluded by project
  decision."

## 24.2 Block FRESH-S, lock 03 (keys only)

- **Lock:** row `35f64059d47e` (`lite_r4/fresh_lock`, supersedes `fa0e3d415404`, which superseded `deb936ea7590`).
  File `docs/preregistration/lite_r4_fresh_lock_03.json`, sha256
  `8c2a7ba27dbabca8e864bc8ca51b0ce7aa76901fe5a0269ff42241bddfe04a33`, 0444. Keys
  `processed/naip_matchups/lite_r4_fresh/keys_locked_03.parquet` (0444). `label_values_read: false`.
- **Audit:** row `e09c63f368d8`, `label_side_clean = 1`:
  - 0 locked chips non-excluded in any split;
  - 4,204 Lite rows scanned, 0 scored on excluded or fresh chips;
  - 0 W8 overlaps with any label source (512 sites), and 0 for VAL-PM7 against the training sources (421 sites);
  - train/val and VAL-PM7 disjoint; 0 shared tile+date chips;
  - imagery only: 211 of 512 sites within 0.11 km of an SSL-corpus chip; 0 for the WaterMAE store.
- **Definition:** national-2b lake/reservoir chips with a Secchi result in water bodies whose every chip has role
  `excluded`. All are `pm7_new`: QC-passed WQP samples **2–7 d** from the image (none ≤ 1 d). They come from NAIP
  2010–2023, and 191 chips are from 2022–23. Exclusions, at water-body level unless stated:
  1. reserved sonde sites, M1 test sites, M6 Track-N test stations;
  2. M2 orbit-v3 test-role water bodies;
  3. TF25 sites of any stratum (same site, same HydroLAKES id, or ≤ 2 km);
  4. ≤ 2 km of a P2 lock site;
  5. 4-state test-role 25-km blocks;
  6. W8 overlap with any label source: national-2b sites of every labelled role, P2 lock sites, and both Lite-safe
     teachers' `seen_points`;
  7. test-role 25-km blocks of the national-1, -2 and -2b splits (Test-N);
  8. chips sharing a NAIP item with any labelled chip (chip level);
  9. 25-km blocks holding a `test_time_n` chip (ruling 02).

  Blocks are assigned by the water body's mean location (centroid rule, as in exclusion 7). **Disclosed:** 1 remaining
  water body has a chip, though not its centroid, inside a block that holds a `test_n` / `test_time_n` chip
  (amendment confirmation review, 2026-12-15).
- **Counts:**

| Set | Chips | Water bodies | Effective (row-weighted) | Stamped-rule MDE (icc 1.0) |
|---|---|---|---|---|
| **Primary** | **660** | **328** | 197.104 | **3.478** |
| ≤ 2021 (descriptive) | 469 | 231 | 141.636 | 4.144 |
| 2022–23 (descriptive) | 191 | 128 | 89.634 | 5.567 |
| Outside every 4-state block (sensitivity) | 423 | 211 | 120.329 | 4.336 |
| LAGOS-US LANDSAT subset (HydroLAKES id, sample ≤ 2020-12-31) | 362 | 176 | 103.674 | 4.748 |

  The LAGOS subset is 362 / 176 under lock 03. Ruling 02's 390 / 187 was the lock-02 count; ruling 01's 485 was the
  pre-B2 count. Chips per unit: 2.012.
- **Different in kind from validation:** 2–7-d labels and 29 % of chips from the 2022–23 cycle make FRESH-S harder
  than ±1-d validation. Spatially it is held out by water body inside validation- and training-role 25-km blocks,
  not by block. These facts go with every result.

## 24.3 Development analogue VAL-PM7 (development data; labels may be read)

- File `processed/naip_matchups/lite_r4_fresh/dev_valpm7_03.parquet` (0444; its sha256 is in the lock record's
  `dev_analogue.keys_sha256`).
- Rule: `pm7_new` `excluded` lake-Secchi chips in water bodies whose non-excluded chips are all `val`/`val_n`;
  minus reserved sites, M2 test-role water bodies, W8 overlap with **training** label sources, chips sharing a NAIP
  item with a training chip, anything ≤ 2 km of FRESH-S, and chips sharing a NAIP item with FRESH-S (10 chips).
- **843 chips, 421 sites, 187 water bodies** (effective 79.322; 4.508 chips per unit).
- **Disclosure (ruling 02 iii):** 545 chips (171 water bodies) sit at sites that also hold a selection-used
  `val`/`val_n` chip. The 298-chip subset (84 water bodies) at sites without one is reported beside every VAL-PM7
  figure. Ruling 02's 553 / 341 were counted before the pm7_new filter and the FRESH-S tile/date drop.

## 24.4 Estimand, statistics, multiplicity

- **Primary estimand:** A2, the macro-average over water bodies of the per-unit paired MdSA difference. The natural
  row-weighted MdSA is reported beside it with equal prominence, and a label needs both to have the same sign.
  Cluster bootstrap over water bodies, B = 10,000. Committed effect: 3.5 (entry 23 §23.3).
- **Reject rule (stamped):** `lite.evaluate.holm_with_ci`, i.e. Holm rejects AND the two-sided 95 % CI excludes 0 on
  the arm's side. Each comparison is therefore at least a one-sided 0.025 test.
- **Family (ruling 02):** the carrier against 21 comparators (§24.5). The fixed pair {S5, P3b-1e-4} keeps its stamped
  Holm form: a Holm family of 2, one target × the fixed pair (D23-17). The other 19 are intersection-union
  components at the stamped per-comparison rule. **The label needs every one of the 21 to reject.**
- **Numerical rule (pre-declared):** every prediction is clipped to [0.05, 30] m before scoring, for every model. A
  unit where any model's prediction is non-finite counts as a loss for the arm in A2.
- **Every-seed rule:** each FP32 seed of the selected arm must beat each fixed comparator. The carrier is the INT8
  seed-0 pipeline within the H-G6 budgets (≤ 3 M parameters, INT8 ≤ 4 MB, ≤ 100 ms per 512² tile, labelled proxy).

### B4 — binding power check before FRESH-S is spent (ruling 01 B4, ruling 02)

1. **Chip-count draw (confirmation C-2).** For each VAL-PM7 water body u, draw n_u from FRESH-S's empirical
   chips-per-unit distribution {1: 178, 2: 72, 3: 37, 4: 18, 5: 8, 6: 5, 7: 2, 8: 5, 9: 1, 10: 1, 12: 1} (lock 03;
   E[1/n] = 0.715), capped at the chips u has. Then draw n_u of u's chips without replacement. This is repeated for
   R = 20 seeded draws, seeds 20261215 + r, r = 0…19.
2. For every one of the 21 comparators c and every draw r, compute the carrier's paired A2 SE_{c,r} by a cluster
   bootstrap over water bodies (B = 10,000). Average over the 20 draws to get SE_c, and scale it to FRESH-S units:
   SE_c × √(187 / 328). (The earlier "at most 2 chips per unit, matching FRESH-S's 2.01" was wrong: that cap gives a
   mean of 1.754 and E[1/n] = 0.623, not FRESH-S's 0.715.)
3. MDE_c = (1.960 + 0.842) · SE_c,scaled. **Binding MDE = max over c.**
4. If the binding MDE is above 3.5, **FRESH-S is descriptive and carries no label.** The same computation on the
   298-chip no-val-site subset is reported beside it, descriptively.

## 24.5 Comparators (all scored on identical FRESH-S chips; frozen code; fixed hyper-parameters)

- **Published-style:** P3a-1e-4, P3a-3e-4, P3b-1e-4, P3b-3e-4 (every run reported; P3a-3e-4 with its instability
  counts), P2a, P2b.
- **Simple:** P1 ×3 (Kloiber linear, log, log-water), S1, S2, S3, S4, S5, S6, S7, S8, S9; S11, which TF25's FIC set
  included and is kept here; the selected arm's own anchor alone (S6 for `r3dec_cf`; the S8-nested anchor for
  `r3dec_cf_mt`); and **S12**.
- **S12, LAGOS-style non-image GBM — frozen here, before any S12 fit:**
  - Model: the S6 model set (`tabular.fit_parity`, frozen `GBM_PARAMS`, seeds 0–2), fitted on the national-2b
    training rows.
  - Features (and nothing else):
    - `lat`, `lon`, `doy`, `naip_year`;
    - HydroLAKES v1.0 attributes of the site's lake (`hylak_id`), from the local
      `processed/hydrolakes/hydrolakes_na_eu.parquet`: `Lake_area`, `Shore_len`, `Vol_total`, `Depth_avg`,
      `Elevation`, `Wshd_area`, plus shoreline development `Shore_len / (2·√(π·Lake_area))`, derived from them.
      (`Res_time` is not in the local file and is not used.)
    - **land cover:** the fractions of the NLCD classes {11 open water, 21–24 developed, 41–43 forest,
      52 shrub, 71 grassland, 81 pasture, 82 crops, 90/95 wetlands}, grouped as water / developed / forest /
      shrub+grass / agriculture (81+82) / wetland, in a 1.5-km-radius disc around the site. Each fraction is taken
      over all non-nodata pixels of the disc. Classes outside the groups (12 ice/snow, 31 barren) are left out, so
      the six fractions need not sum to 1.
  - Land-cover source: Annual NLCD Collection 1.2 CONUS Land Cover (USGS; "Annual NLCD has no restrictions on the
    use of science products"; doi:10.5066/P94UXNTS). Official MRLC data bundles:
    `https://www.mrlc.gov/downloads/sciweb1/shared/mrlc/data-bundles/Annual_NLCD_LndCov_{2011,2016,2021}_CU_C1V2.zip`
    on `/shared/data03/bcheng/lite_r4/nlcd`, with the URL and sha256 of each file in `download_manifest.tsv`.
    **Downloaded 2026-12-14** (sizes equal ScienceBase's listing for item `697b9279b66b0197c3043cc3`):
    - 2011: 1,384,296,189 bytes, sha256 `626305e8…69bc`;
    - 2016: 1,392,930,914 bytes, sha256 `dbc15eb6…5f32`;
    - 2021: 1,412,103,764 bytes, sha256 `25dbaac5…578c`.
  - **Year rule:** the NLCD year nearest the sample year among {2011, 2016, 2021}; ties go to the earlier year.
  - Sites without a HydroLAKES id get NaN morphometry (LightGBM's missing-value path).
  - **Fallback, frozen now:** if any of the three NLCD files fails to download or fails its checks, S12 runs on
    location + season + morphometry alone and is reported as "S12 (morphometry-only fallback)". The fallback cannot
    be chosen after any S12 number exists.
- **Matched baseline-only ensemble:** only if an ensemble carrier is credited (not planned).
- **LAGOS-US LANDSAT (descriptive, reported whatever the result):** the published per-lake predictions (EDI,
  doi:10.6073/pasta/128700feb3bbc3ffe5800e7b232bd81f; licence opened before download) on the 362-chip / 176-unit
  subset, matched within its own 7-d window.
  - **Caveat:** its Full-data random forest was trained on LAGOS-US LIMNO / WQP rows that may include these samples,
    which can only favour it.
  - **Scope sentence:** if Lite does not beat it on this subset (A2 point estimate), every claim text says that Lite's
    value is for single-date sub-metre aerial imagery and for lakes below LAGOS's 4-ha floor, not "the first to
    estimate Secchi at these lakes".

## 24.6 Candidates, caps and their state

| Arm | Information | Configs (cap) | State |
|---|---|---|---|
| **C0** `r3dec_cf` (F4 selection of entry 23; INT8 seed 0) | 0.6 m within-chip pattern, bounded residual on the S6 anchor | 1, frozen | must pass G3 (§24.7); fails on validation today (edge 0.87 over the anchor alone, 1.34 over P3b) |
| `r3dec_cf_mt` | same, S8-nested anchor | 1, frozen | G3 only; never chosen by its TF25 result |
| **C1 HistLite** | the site's own earlier NAIP cycles (FIC-4 "a lake's multi-year image history") | ≤ 2: history = up to the 4 most recent earlier years (C1a) / the 2 most recent (C1b) | **main remaining candidate**; §24.8 |
| **C2** Clay v1.5 anchor | ~70 M-chip pretraining | screen, 2 forms | **KILLED at G1**: Secchi 36.449 (`9e40bf98406e`) and 36.832 (`9b3d3102ff13`) against a bar of 33.623; gate row `9a98dd38c8bc` |
| **C3** LakeSet | whole-lake geometry, same flight | ≤ 2 | only if ≥ 60 % of units have ≥ 3 water chips per flight |

Every configuration is counted and registered. Parity twins get matched budgets: S5-hist and S8-hist on the same
history features, and P3b-hist with 3 seeds and the same epochs as P3b.

## 24.7 Gates (one fence for every arm, C0 included; the lead keeps no later discretion)

| Gate | Test | On failure |
|---|---|---|
| G0 | lock 03 + clean audit 03 before any round-4 fit | no fit |
| G2 (C1 data) | ≥ 70 % of national-val, VAL-PM7 and FRESH-S units have ≥ 1 earlier NAIP cycle (label-free; test-covariate-informed, listed as such) | C1 descriptive |
| **G3** | per-seed mean Secchi beats each of P3b-1e-4, S5, S8, the anchor alone, S12 and the arm's parity twin by ≥ 2.0 on national validation **and** on VAL-PM7 (reported also on the 298-chip subset); every seed better | not carried |
| G4 | removing the arm's new information costs ≥ 1.0 on both dev sets | credited to parity, not to the signature |
| B4 | §24.4 | FRESH-S descriptive |
| G5 | lead stamp of this entry + code review passed | no FREEZE, no look |

**Selection:** F4 (per-seed mean, seed range, tie to the smaller pipeline), fence first, on both dev sets. If no arm
passes G3, FRESH-S stays reserved and unread.

## 24.8 C1 HistLite, specified before any C1 number (reconciled with `sentinel/models/litev2/r4hist.py`, condition C-1)

The code in `r4hist.py` and `scripts/data/build_lite_r4_history.py` is the specification below. Both are pinned in
code pin 03 before any extraction or fit.

- **Which sites, and when:**
  - **Development extraction (now):** national-2b `train`, `val`, `val_n` and VAL-PM7 sites only. Every site table
    passes `r4.assert_disjoint` against lock 03, so no FRESH-S site, water body or 2-km neighbour is extracted.
  - **FRESH-S history:** imagery only, no label, extracted by the same code **after the lead's stamp of this entry and
    before the FREEZE**, under the code pin of the look.
  - Gate G2's FRESH-S coverage is counted beforehand from the NAIP catalogue alone (label-free).
  - P2 (river) training rows get no history (zeros plus the missing-history indicator).
- **Which items:**
  - every Planetary Computer `naip` item 2010–2023 that contains the site (the cached catalogue
    `interim/naip_catalog/wqp_sites/items.jsonl`, read only);
  - **one item per year:** the latest acquisition date in that year, and on that date the most interior DOQQ
    (`naip.sites_in_items`, the national build's rule, then `r4hist.history_pairs`);
  - year strictly earlier than the labelled chip's NAIP year;
  - **at most the 4 most recent such years** per labelled chip.
- **Grid:**
  - each history chip is read at native GSD over a **fixed 256 m × 256 m footprint** centred on the site, then
    area-resampled (box filter) to a **common 1.0-m grid, 256 × 256**;
  - a 1.0-m cell with any outside-image native pixel is 0;
  - at training and look time the history chip is centre-cropped to the labelled chip's own footprint
    (256 × its GSD, in metres) and bilinearly resized to 256 × 256. It is then co-registered with the labelled
    chip (national build, native GSD 0.3–1.0 m) to within NAIP's horizontal accuracy, which is metre-level
    between cycles; the crop and resize interpolate;
  - storage on `/shared/data03/bcheng/lite_r4/history/`.
- **Radiometric handling:** every chip, labelled and history, is standardised per band by its own DOQQ's
  `{band}_mean` and `{band}_std` from `naip_scene_stats` (the national build's function). The statistics come from
  a 1/16-decimated read of the whole DOQQ, over pixels that are non-zero in every band. This removes per-scene vendor/cycle colour balance before any comparison. Outside-image pixels stay
  masked (0 after standardisation, with a validity channel).
  - **median channel (4):** the per-pixel median of the standardised history chips, over valid pixels;
  - **difference channel (4):** the standardised labelled chip minus that median.
- **Input:** labelled chip (4, standardised as above), median (4), difference (4), and a validity channel (1). The
  MobileNetV4-S stem is widened to 13 channels; new filters are initialised from the RGBN filters (median) and from
  zero (difference, validity).
- **Architecture:** otherwise exactly `r3dec_cf`: S6 anchor, bounded residual, no context in the image branch, KD 0.
- **Recipe:** seeds 0–2, 40 epochs, warm start as `r3dec_cf`.
- **Ablation:** median, difference and validity channels zeroed. **This ablation is not C0:** its labelled-chip
  input is DOQQ-standardised, while C0 (`r3dec_cf`) takes raw DN. The C0-vs-ablation difference is reported
  separately as the effect of the standardisation.
- **Missing history:** zeros plus a 0/1 indicator in the head.
- **Configs:** **C1a = up to the 4 most recent earlier cycles; C1b = the 2 most recent.** "All earlier cycles" is
  withdrawn in favour of the cap of 4.
- **Parity:** S5-hist and S8-hist add the 98-feature chip statistics computed on the history median chip (after the
  same standardisation), and their differences from the labelled chip's. P3b-hist gets the same vector at its parity
  head.
- **Compute:** ≈ 3 GPU-h for fits, ≈ 1.5 for the ablation and ≈ 3.6 for P3b-hist, in ≤ 2-h segments.
- **Extraction:** CPU, network-bound, 4 workers, nice 10, in ≤ 1.9-h resumable segments.

## 24.9 Compute, disk, rules

- **GPU:** ≤ 16.6 h, only through `sentinel/core/gpu.py` with an explicit list and `--min-free-mb`; never GPU 2;
  ≤ 2-h segments.
- **CPU:** 4 threads, nice 10; a new lane only at 1-min load < 60, stop above 80.
- **Disk:** everything large goes on `/shared/data03`; all writes stop if `/` drops below 65 GB. **Overrun
  recorded:** the NLCD bundles take 4.19 GB against plan §9's "≤ 1 GB" for S12 data (off `/`).
- **Commits:** none by M7.
- **Pinned files:** never edited while a run under their pin is live. The 2026-12-14 incident is logged as R4-INC-1
  in the backlog.

## 24.10 What this entry does not do

It authorises no FREEZE and no look. It reads no FRESH-S label. It does not change A3, the committed effect, the
stamped estimand, the reject rule or any spent block. It does not reuse TF25 for any choice.
