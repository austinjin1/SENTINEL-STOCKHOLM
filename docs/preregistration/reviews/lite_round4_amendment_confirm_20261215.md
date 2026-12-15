# Confirmation review: Lite round-4 amendment (`docs/preregistration/lite_round4_amendment.md`, entry 24)

**Reviewer:** the independent reviewer of the plan review and the re-check (AI-assisted). Written 2026-12-15.
**Scope and method**
- Read-only, CPU only, nice 15, 4 threads; no registry row written.
- Keys and presence columns only. I read no `y_*`, `cens_*` or `lim_*` value of FRESH-S, VAL-PM7 or any protected
  role.

**Inputs checked**
- the amendment, mtime 21:14:15 EST;
- ruling 02 (row `94859ee60225`);
- lock 03, row `35f64059d47e`: `lite_r4_fresh_lock_03.json`, sha256 recomputed as `8c2a7ba27dbabca8…fe04a33`
  (matches); `keys_locked_03.parquet` and `dev_valpm7_03.parquet` (both sha256 match the lock record);
- audit 03, row `e09c63f368d8`;
- pin 02, row `9c837843b775`: `lite_r4_codepin_02.json`, sha256 recomputed as `aa2c9ebe…d5992` (matches).

## Verdict: CONFIRM WITH THREE CONDITIONS before the stamp

- **What is ready to stamp now:** lock 03, VAL-PM7, the multiplicity rule, S12, LAGOS and the gates.
- **What must change first:** three text fixes (§2 B4 matching, §4 C1 spec, D12 filing). None of them needs a new
  lock.
- **Conditions:**
  - **C-1:** reconcile §24.8 (C1) with `r4hist.py`, which already deviates from it;
  - **C-2:** correct the B4 chips-per-unit matching;
  - **C-3:** file the D12 novelty check, which entry 24 itself says comes "before the stamp" (l.16-17). It is not
    filed: `docs/novelty_checks/` holds only `lite.md` and `lite_round3_20261207.md`.

---

## (1) Ruling 02 implemented: VERIFIED, with one note

| Ruling 02 item | Where | Check |
|---|---|---|
| z 1.960 for all 21; Holm-2 kept for {S5, P3b} | §24.4 l.84-88, B4 step 3 l.100 | ✓ Matches `evaluate.py:172-182` + `tf25_stats.py` CI rule; "every one of the 21 must reject" |
| `test_time_n` excluded (lock 03) | §24.2 exclusion 9; lock row `35f64059d47e` | ✓ 24 water bodies / 43 chips dropped; reproduced (§5) |
| VAL-PM7 pm7_new only | `r4.py:120-128` (filter on `source2 == "pm7_new"`); dev file | ✓ 843 / 843 `pm7_new`; gap 0 (≤ 1 d) / 380 / 257 / 206; 0 chips ≤ 1 d |
| chips-per-unit matching | B4 step 1 | **implemented, but not a match** (§2) |
| disclosure subset | §24.3 l.75-77; lock `dev_analogue.no_val_site_subset` | ✓ 545 chips (171 wb) at val sites; **298 / 84** without; recounted |
| tile/date drop | lock dev step `6_shared_tile_date_fresh_s` | ✓ 10 VAL-PM7 chips dropped. 0 VAL-PM7 chips share a NAIP item with lock 03 or with train (recounted). My re-check's "9" counted FRESH-S chips; 10 is the VAL-PM7 side. |
| sources check | `r4.assert_sources_clean` l.266-279; audit 03 | ✓ The FRESH-S check uses all label sources (512 sites, 0). VAL-PM7 is checked against **training** sources (421 sites, 0). FRESH-S ↔ VAL-PM7 is covered by `assert_disjoint` (audit `disjoint_VAL-PM7: true`). My lock-02 W8 check including the Orbit lake rule gave 0, and both 03 sets are subsets of the 02 sets (verified), so it is still 0. Minimum distance 2.06 km. |
| S12 frozen + fallback | §24.5 l.111-135 | ✓ (see §3) |
| LAGOS 362 / 176 + caveat | §24.2 l.59-62, §24.5 l.137-144 | ✓ recounted 362 / 176 from `hylak_id` + `sample_date ≤ 2020-12-31`; caveat restored; 485 → 390 → 362 history stated |
| pin 02 lists the corrected dev file and lock 03 | `lite_r4_codepin_02.json` | ✓ both listed. **But `sentinel/models/litev2/r4hist.py` (written 21:16:35, after pin 02) is not pinned** (see §4). |

**Note on exclusion 9.** The rule uses the water body's mean location (and `test_time_n` blocks taken from chips or
their water-body means). This is consistent with exclusion 7. Exactly 1 remaining FRESH-S water body has a chip
(not its centroid) inside a block that holds a `test_n` / `test_time_n` chip. This is acceptable under the stated
centroid convention; disclose it, no action needed.

## (2) B4 scaling: the unit scaling is correct, the chips-per-unit "match" is not (condition C-2)

- **The unit scaling is fine.** `SE × √(187 / 328)` is right for the A2 macro mean over independent water bodies:
  SE ∝ 1/√units, 187 VAL-PM7 units → 328 FRESH-S units.
- **The cap does not match FRESH-S.** "At most 2 chips per water body" does not reproduce FRESH-S's within-unit
  noise. Per-unit A2 noise scales roughly with E[1/n]:

| Set | Mean chips/unit | Single-chip units | E[1/n] |
|---|---|---|---|
| FRESH-S (lock 03) | 2.012 | 54.3 % (178 / 328) | **0.715** |
| VAL-PM7 raw | 4.508 | 24.6 % | 0.456 |
| VAL-PM7 capped at 2 | 1.754 | 24.6 % | **0.623** |

- The amendment's l.96-97 says the cap "matches FRESH-S's 2.01 chips per unit". That is not true of the mean
  (1.754) or of the noise-relevant quantity. The cap still under-states the FRESH-S SE, by up to √(0.715/0.623) ≈
  1.07×, if within-unit noise dominates.
- **A single seeded draw** makes SE_c depend on one random subsample.
- **Fix (text only, before any B4 number exists):**
  1. For each VAL-PM7 unit, draw n_u from FRESH-S's empirical chips-per-unit distribution
     ({1: 178, 2: 72, 3: 37, 4: 18, 5: 8, 6: 5, 7: 2, 8: 5, 9–12: 3}), capped at the chips available.
  2. Repeat over R = 20 seeded draws (seeds 20261215 + r).
  3. Take the **mean** SE_c over draws. Simpler alternative: report max(SE_c,cap-2 × 1.071, SE_c,matched).
  4. Keep `× √(187/328)` and z 1.960 + 0.842.

## (3) S12 HydroLAKES substitution: frozen and reasonable

- **The columns really are missing.** The local `processed/hydrolakes/hydrolakes_na_eu.parquet` has `Hylak_id,
  Lake_name, Country, Continent, Lake_area, Shore_len, Vol_total, Depth_avg, Elevation, Wshd_area, Pour_long,
  Pour_lat, geometry, region` (1,075,646 rows). `Res_time`, `Shore_dev` and `Dis_avg` are absent, so `Res_time`
  cannot be derived (in HydroLAKES it is Vol_total / Dis_avg). Dropping it is correct and is stated.
- **Shoreline development** as `Shore_len / (2·√(π·Lake_area))` is HydroLAKES' own definition of `Shore_dev`, with
  compatible units (km, km²). It is correct.
- **The features are frozen:**
  - lat, lon, doy, naip_year;
  - six morphometry fields + Shore_dev;
  - six grouped NLCD fractions in a 1.5-km disc;
  - year rule: nearest of {2011, 2016, 2021}, ties to the earlier year;
  - NaN for sites with no `hylak_id`;
  - the S6 model set with frozen `GBM_PARAMS`, seeds 0–2.
- **The morphometry-only fallback** is pre-declared and cannot be chosen after an S12 number. ✓
- **NLCD files.** All three are on `/shared/data03/bcheng/lite_r4/nlcd`. I recomputed their sha256 and they equal
  `download_manifest.tsv` (2011 `626305e8…69bc`, 2016 `dbc15eb6…5f32`, 2021 `25dbaac5…578c`). `download.err`
  reads "done".
- **Minor points:**
  - the NLCD bundles total 4.19 GB, against plan §9's "≤ 1 GB" for S12 data. Record the overrun; it is off `/`;
  - the NLCD class grouping omits 12/31/51/72–74, so the fractions do not sum to 1. That is harmless if it is
    applied identically everywhere; state it;
  - no S12 code or row exists yet (registry checked), so the freeze precedes any S12 number.

## (4) C1 HistLite spec frozen before any C1 number: TIMING VERIFIED, CONTENT NOT CONSISTENT (condition C-1)

**Timing**
- No C1 number exists. No `lite_r4` registry row concerns C1, history or `hist` (I listed all 30 `lite_r4` and
  round-4 rows). `/shared/data03/bcheng/lite_r4/history/` does not exist. No C1 job is running.
- The amendment (21:14:15) predates the C1 code.

**Content.** `sentinel/models/litev2/r4hist.py` (21:16:35; **not in pin 02**) already differs from §24.8 in four
places:

| Item | Amendment §24.8 | `r4hist.py` |
|---|---|---|
| Sites extracted | "every … FRESH-S site" | "FRESH-S sites are never extracted here", citing a "lead message of 2026-12-15"; FRESH-S coverage is computed from the catalogue only |
| Cycles | C1a "all earlier cycles" | at most `MAX_CYCLES = 4` most recent earlier years, so C1a ≠ "all" |
| Grid | "national build's code (256 px, 0.6 m; 0.3 m block-averaged 2 × 2)" | a 256 m footprint area-resampled to **1.0 m**, 256 × 256, then centre-cropped to the labelled chip's footprint |
| Selection of items | "every item that covers the site" | "one item per acquisition date: the most interior DOQQ" |

None of these is wrong in itself. But **the stamped text must be the spec the code runs.**

**Fix: amend §24.8 to the code, or the code to §24.8, before the stamp.** In either case:
- state when FRESH-S history is extracted: imagery only, after the stamp and before the FREEZE, under the pin of the
  look;
- add `r4hist.py` to a pin 03;
- state the radiometric handling of the difference channel across NAIP vendors or cycles. It is not specified, and
  the C1 signal depends on it.

**No FRESH-S label value read: VERIFIED as far as code, registry and files show.**
- Lock and audit read `r4.KEY_COLS` only. Lock 03 adds `source2`, a build-provenance key, not a value.
  `label_values_read: false` is set in `35f64059d47e` and `e09c63f368d8`.
- The only development rows are the C2 screen on national val (`9e40bf98406e` … `9a98dd38c8bc`, n = 1,310 / 597 /
  15 / 451 / 41 / 495, val split).
- `r4hist.py` reads FRESH-S keys only (`fresh_chips()` → lock keys) and no label table.
- The R4-INC-1 incident (pinned `r4.py` briefly edited while the pin-01 embed ran, then restored byte for byte) is
  logged in the backlog l.46-60. It does not touch FRESH-S labels.

## (5) Independent recount of lock 03 from keys: EXACT

Method:
1. From my own lock-02 reproduction (re-check §(a); chip set identical to `keys_locked_02.parquet`), I took the
   25-km blocks of every `test_time_n` chip and of every `test_time_n` water-body mean.
2. I dropped the FRESH-S water bodies whose mean location falls in one of those blocks.

| Quantity | Mine | Lock 03 |
|---|---|---|
| Water bodies dropped | 24 | 24 |
| Chips / sites / units | **660 / 512 / 328** | 660 / 512 / 328 |
| Chip-id set | identical | — |
| Chip-id sha256 | `a27888f8…30fb1` | matches |
| Effective | 197.104 | 197.104 |
| MDE 1.65·3.98·√(92/328) | **3.478** | 3.478 |
| Chips per unit | 2.012 | 2.012 |
| ≤ 2021 stratum | 469 / 231 | as amendment |
| 2022–23 stratum | 191 / 128 | as amendment |
| Outside every 4-state block | 423 / 211 | as amendment |
| LAGOS subset | 362 / 176 | as amendment |
| Label gap | 2–7 d (min 2, max 7) | — |
| Lock 03 ⊂ lock 02; VAL-PM7 03 ⊂ VAL-PM7 02 | yes | — |
| VAL-PM7 | 843 / 421 / 187, all `pm7_new`, all `excluded` | as amendment |

A3 is met (3.478 ≤ 3.5) with a margin of 0.022, as stated. B4, with the C-2 fix, decides confirmatory status.

## Conditions, ranked

1. **C-1.** Reconcile §24.8 with `r4hist.py`: sites, cycles cap, grid, item choice, radiometric handling and when
   FRESH-S history is extracted. Pin `r4hist.py` (pin 03) before any C1 extraction or fit.
2. **C-2.** Replace B4 step 1's cap-2 draw with a draw matched to FRESH-S's chips-per-unit distribution, averaged
   over 20 seeded draws, or the stated conservative alternative. Correct the "matches 2.01" sentence.
3. **C-3.** File `docs/novelty_checks/lite_round4_<date>.md` (D12), as entry 24 l.16-17 requires before the stamp.
4. **Minor.**
   - Record the NLCD disk overrun (4.19 GB against ≤ 1 GB).
   - State that the NLCD groups do not sum to 1.
   - Disclose the one water body with a chip in a Test-N-adjacent block under the centroid rule.
