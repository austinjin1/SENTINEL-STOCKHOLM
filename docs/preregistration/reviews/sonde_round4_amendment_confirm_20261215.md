# Reviewer confirmation: M1 SENTINEL-Sonde round-4 amendment (2026-12-15)

**Reviewer:** the independent reviewer agent (AI-assisted) of the plan review
`reviews/sonde_round4_plan_review_20261215.md` (stamped in ruling 01 at sha `bdc3b1fa…`). Read-only, except for this
file.

**Under review:**

| File | sha256 | Registry row |
|---|---|---|
| `docs/preregistration/sonde_round4_amendment.md` (mode 664) | `1211cbcc3efcdeeda0c750ba5ddea3b0bf63a1bc8243d3582a754309253a6298` | — |
| `docs/preregistration/sonde_round4_code_pins_v2.json` | `af0d70e7a686519bfda2c0d5fa2388c5071cc46314752340914f25e38b05c483` | `e7d33a558c59`, supersedes `67514a1223e1` |
| `docs/preregistration/sonde_round4_lead_ruling_01_20261215.md` | `9ba6c3d9…` | `d2f3cf9ebf9b` |

**Pin check.** I re-hashed all 71 pins of v2 against disk.
- 65 file pins match, including the amendment, ruling 01, my plan review, the round-3 amendment, `sota_campaign.md` and
  the plan.
- Of the 6 `$RUNS`/`$DATA` pins, the 4 file pins also match: the fold-1 SONDE-HX OOF, the fold-1 GBM OOF, `folds.json`
  and `sites.parquet`. The other two are directory pins (the fold-1 booster store and the Chronos per-site files),
  which I did not re-hash.

**Rules kept:**
- No label value of the new-site block or of any fold-2/3 row was read.
- CPU only, nice 15.
- No registry write; nothing edited but this file.

## Verdict: **CONFIRMED WITH CONDITIONS**

The amendment implements B1–B7 and ruling 01 faithfully on every point the coordinator asked about.
- The 22 / 20 reference lists are correct, and each has a compute line.
- The gate is the minimum over references.
- Dropping R4-A is legitimate.
- The TSFM choices are defensible.

Four conditions must be met before the stamp. None needs a redesign.
- **C1:** reference final seeds. This is an inherited rule the budget silently drops.
- **C2:** the RQ4-1 guard must meet the specification in §3 below.
- **C3:** the TimesFM-3.0 licence wording and its consequence for R4-S.
- **C4:** two Zenodo remnant files still hold reserved-site IDs.

---

## 1. Fidelity to B1–B7 and ruling 01

| Item | Amendment | Check |
|---|---|---|
| **B1** | §2: M1-H3 primary population 644, under its stamped rules (design-B windows, S1b, S-T, same-sensor sensitivity, streams-only cells). Exact-G counts row before any round-4 fit. DO only if G ≥ 53. M1-N one-look coupling restated. Pool × WY2024–25 and test-role cells not used. | **Faithful.** It matches ruling 01 B1 and round-3 amendment §2.2–§2.6. The exact G is blocked on RQ4-1 (§3 below). |
| **B2** | §0, §3: fold 1 is design data only. G-0 runs on folds 2 + 3 pooled, once, after E1–E4 are stamped. No fold-2/3 metric before that. The fold-2 status is reported. | **Faithful, and the facts check out.** Fold 2's SONDE-HX OOF was written 14:44 local = 19:44Z (`fold2/sonde_hx_C1_s0/`). Fold 2's GBM store holds **27** booster `q*.txt` files (7 units). `fold3/` is empty. No M1 registry row about fold 2 exists since 2026-12-14T19Z. The only fold-2 row is `398003051097`, the `sonde_r3/scale_floor` row of **fit** rows (floors, pooled SD, \|z\| maxima). The amendment's "fit-row counts row" undersells it, but it holds no OOF metric. `sonde_r4/*` rows are only the 60 `diag_fold1` rows and the 2 `code_pins` rows. `round4_dev/` holds only `diag_fold1/`, so the R4-A screen never ran. |
| **B3** | §5: §8 cross-fit on OOF rows. One simplex weight vector per variable × lead block ({6, 12}, {24, 48, 72}). Deterministic mirror descent with vertex and equal-weight fallbacks. Fold 2 scored with weights from folds 1 + 3, and fold 3 with weights from folds 1 + 2. No ES rows. G-1 weights from all three folds. | **Faithful.** CRPS is convex in w: the combined quantiles are linear in w, and pinball loss is convex. No row is both a fitting row and a scored row within one evaluation. |
| **B4** | §4, §7: the seeds qualifier deleted, so each GPU-LightGBM refit is a seed (3 at G-1). Cap 5 (R4-B, R4-S, R4-C full, R4-C LoRA, reserve). Every G-0 outcome registered under `sonde_r4/g0`, wins and losses. | **Faithful.** See C1 for the references' seeds. |
| **B5** | §6: 22 references for temperature, 20 for SC and DO. §7: the gate statistic is min over r ∈ R_v of median_site_skill(c, r). G-0 also needs pooled skill > 0 against every reference. | **Faithful.** Count for temperature: P-H, P-D and CLIM (3); GBM Q19, Q and LS (6); LSTM ×2 (8); R-NH ×2 (10); MF ×2 (12); TFT ×2 (14); Chronos-2 U/M/C (17); TimesFM-3.0 U/C (19); EW-2 (20); EW-ALL (21); REF-STACK (22). SC and DO drop the 2 TFT configurations: 20. **Each has a compute line**: CPU for P-H, P-D, CLIM, EW-2, EW-ALL and REF-STACK; A1–A2 for GBM; A3 LSTM; A4 R-NH; A5 MF; A6 TFT; Chronos-2 from the existing fold files plus B4 for the new sites; A7 plus B4 for TimesFM-3.0. No best-of selection and no fold-1 pruning (l.246-247). The climatology product exists (`sentinel/models/sonde_v2/hourly.py:42`, `ref_window_hourly_clim`, design B). |
| **B6** | §8: Zenodo tables read. TimesFM-3.0 U/C added. TiRex-2, Moirai 2.0 and TimesFM-2.5 not added, with reasons. Chronos-2 and TimesFM-3.0 corpora disclosed. | **Faithful.** See §4 and C3. Every number in the §8.1 table matches `results/table_main.csv` of the archive to the printed precision. |
| **B7** | §9: cap 350 stop-and-ask, two stages, re-projection before Stage 2. CPU forecast-only GBM path with zero-progress stop. Entry 24 superseded by E1. | **Faithful in structure.** The arithmetic is checked in §6, together with C1. |
| Loaders | §10: `assert_no_reserved` in every round-4 loader | **Verified** in the three pinned scripts (`sonde_r4_gbm_es_forecast.py:72`, `sonde_r4_diag_gbm_vs_hx.py:107`, `sonde_r4_stack_screen.py:62`). E1–E4 must add it, each with a refusal test. |
| Non-blocking 8–11 | ≥ 30-row rule with S-1 parity (E1). Coverage corrected to 0.79–0.91. R4-C checkpoint groups disjoint from the weight rows. | **Faithful** |

**C1 (required): learned-reference final seeds.**
- The amendment inherits every round-3 rule it does not change (l.15-16). Round-3 §6 requires "3 seeds of the selected
  configuration (and of **every learned reference's** selected configuration)" (`sonde_round3_amendment.md:462`).
- Stage 2 books **one** final fit per reference configuration (B2 "GBM Q19 + LS finals", 30; B3 "one fit per
  configuration", 22). It does not name this as a change.
- With 3 seeds per configuration, B2 becomes about 90 and B3 about 66. Stage 2 is then about 261, and the total
  **about 451 GPU-h, over the 350 cap**.
- The amendment must do one of two things:
  - (a) state the change to round-3 §6, with its rationale, for a lead ruling;
  - (b) book the 3 seeds and present the cap decision now.

  The rationale for (a) would be that each configuration counts separately in the minimum.
- The gate must also say how reference seeds enter: per seed, or seed-averaged. A seed-averaged reference is the
  stronger one.

## 2. Is dropping R4-A as a candidate legitimate? **Yes. Not bar-lowering.**

- R4-A combined two references (GBM Q19 and Chronos-2 zero-shot). Under the stamped X8/A5 rule (round-3 §8,
  `:491-496`), an ensemble candidate must beat the matched baseline-only ensemble. That ensemble contains R4-A's
  members, so R4-A could claim no more than that "references combined beat references" (plan review §3.2).
- R4-A now lives on as **REF-STACK**, a stack of every baseline configuration. It joins the reference set of **every**
  candidate. This **raises** the bar: R4-B and R4-S must each beat REF-STACK by +0.02 at every lead.
- **R4-S** = REF-STACK members + R4-B, under the same rule. Its matched control is REF-STACK. Any margin over REF-STACK
  is therefore attributable to R4-B alone, and the label wording says so (l.166-167).
- **No number came from R4-A's development code.**
  - `sonde_r4/*` registry rows are only the 60 fold-1 diagnosis rows and 2 code-pin rows.
  - No screen output exists.
  - The ES-forecast job was killed in its CPU build (`runlog/review_events.log:225`).
  - Its code stays pinned for provenance only (l.43-46).
- The amendment states the expectation of failure before any result (l.326-327). Good.

## 3. RQ4-1: counts-only read of the locked new-site tiers

### 3.1 Is it safe?

**Yes, in principle, if the guard below is used.**
- In the hourly builder, `<var>_n` is the number of IV readings in the hour, and `<var>_prov` is the hour's
  provisional flag, `max(provisional)` as a boolean (`sentinel/data/sonde_hourly.py:44-46, 70-71`). Neither is a label
  value.
- The design-B windows and the "+72 h row is present and Approved" test need only the `time_utc` index, `_n` and
  `_prov`.
- `integrity.parquet` (1,829 rows) has per-tier first/last timestamps and per-column non-null counts, but no per-day
  index and no approval codes. The amendment is right that it cannot give the exact G.

### 3.2 What must not happen

**Today's unlock path is scorer-only.**
- `lock_newsites.unlock_in_process` requires an open look claim (`scripts/data/lock_newsites.py:52-56`).
- `newsite_guard._enforce` requires `purpose == "score"` and a lead freeze (`sentinel/data/newsite_guard.py:99-115`).
- Neither may be weakened or reused for counts. RQ4-1 needs a **new, separate** function, so the scorer path stays as
  stamped.

### 3.3 The guard must refuse

1. **Any column outside an exact allow-list**, using a full-string match.
   - Allowed: `time_utc` (the index) and `^(temp_c|spcond_uscm|do_mgl)_(n|prov)$`.
   - Refuse `columns=None` (all columns), every `_mean`, `_min`, `_max` and `_median` column, and every other
     variable.
   - Check the projection against the file schema before reading.
2. **Every tier but `hourly`.** Refuse `dv` and `daily_iv`: they hold values only, and M1-H3's G is an hourly-tier
   count.
3. **Footer metadata.** Parquet column-chunk statistics hold the **min/max of the value columns**. Any call that
   returns or logs `ParquetFile.metadata`, `row_group(i).column(j).statistics`, or the schema with statistics would
   leak label values.
   - The guard reads only `pyarrow.parquet.read_table(path, columns=<allow-list>)` internally.
   - It never exposes a `ParquetFile` or metadata object, and never prints the schema beyond column names.
4. **Returning per-hour data.** The guard computes the design-B windows and scorable +72 h counts inside the function.
   - It returns only per-(site, variable) integers: days with data, window start and end as dates, scorable issue
     days, scorable +72 h rows. It also returns the per-variable HUC4 G.
   - No per-hour arrays are returned, cached or written.
5. **Any non-reserved or unknown site.** Paths are built only from the sha-pinned new-site list, so the directory is
   never listed.
6. **Running without a lead authorisation record, or more than once.** The record is a lead-written file pinning the
   counts script's sha. A second run is refused unless the lead re-authorises, and both runs are reported.
7. **Running while any look claim is open** (`sonde/looks/*/CLAIM.json` without `SCORED.json` or `ABORTED.json`), so
   the scorer's lock state is never interleaved.
8. **Any content change.**
   - Verify the content pin `e615a10c…` before and after.
   - Unlock **per file, just in time**: chmod one file to 0400, read the projected columns, chmod it back to 000 in a
     `finally`.
   - The directory stays 0300 (open by name, no listing).
   - Every agent runs as the same user, so a whole-tier unlock would open the values to every concurrent process.
     Per-file unlocking keeps that window to milliseconds.
   - Each unlock and relock is appended to `lock_log.jsonl` (as one aggregate record with `n_files` is fine).
   - A crash leaves at most one file at 0400. The next lock check must detect and re-lock it.

### 3.4 Output must not trip the M1-H3 look's own audit

- `reserved.preclaim_audit` refuses the look if **any** registry row since 2026-11-09, or any `*run*.json`,
  `*manifest*.json` or `data_info.json` under `sentinel_runs`, contains a reserved site ID
  (`sentinel/data/reserved.py:67-110`).
- The **counts row must therefore hold aggregates only**: per variable G, sites, and S-T and S1b counts. No site IDs.
- Any per-site detail goes to a file whose name and location the audit does not scan, or into the look's exempt
  directory, with its sha recorded in the row.

### 3.5 Tests and review

- Refusal tests in a scratch copy are required for each of items 1–8.
- One mutation test: drop the allow-list check. The suite must then fail.
- E1-style independent review, then the lead's stamp, before it touches the locked tier.

### 3.6 Related gap (not blocking now)

- `newsite_guard.FREEZES` and `LOOK_DIRS` know only the `ew_v3` and `m1n` looks (`newsite_guard.py:33-36`).
- The joint M1-H3 + M1-N look (RQ-4) needs its look route defined before G-1.

## 4. TimesFM-3.0 added; TiRex-2 and Moirai 2.0 left out

### 4.1 Leaving out TiRex-2 and Moirai 2.0 is reasonable

From the archive's `table_main.csv` and `friedman.json`:

| Method | rCRPS | rMAE 1–6 h | rMAE 7–24 h | rMAE 25–72 h |
|---|---|---|---|---|
| TimesFM-3.0 + cov | 0.640 | 0.319 | 0.727 | 0.839 |
| Chronos-2 + cov | 0.650 | 0.333 | 0.741 | 0.852 |
| TiRex-2 + cov | 0.660 | 0.342 | 0.778 | 0.856 |
| Moirai 2.0 | 0.702 | — | — | — |

- **TiRex-2 + cov is behind both covariate TSFMs we include, in every lead block.**
  - Friedman mean ranks: TimesFM-3.0 + cov 4.22, Chronos-2 + cov 5.667, TiRex-2 + cov 5.784, with critical difference
    1.62.
  - TiRex-2 + cov is therefore statistically indistinguishable from Chronos-2 + cov, which is in the set, and
    significantly behind TimesFM-3.0 + cov, which is also in the set.
- **Our covariates are stronger than the benchmark's.** Our references get **future** NWP covariates; the benchmark's
  covariates are past-only for every method. TiRex-2 cannot use future covariates, per the amendment; I did not verify
  its API. The gap should widen in our setting, not close.
- **Uni models at 6 h.** On our fold 1, Chronos-2 **uni** beat cov at 6 h for all three variables (by +0.03 to +0.05
  against GBM; `round4_dev/diag_fold1/by_var_lead.csv`), so uni TSFMs can bind at 6 h.
  - TiRex-2 uni is the best uni TSFM overall (rCRPS 0.662, against 0.677 for Chronos-2 and 0.681 for TimesFM-3.0).
  - At 1–6 h, though, TimesFM-3.0 uni (rMAE 0.342) matches TiRex-2 uni (0.344), and TimesFM-3.0 uni is included.
    Acceptable.
- **Moirai 2.0** (0.702) is the weakest TSFM in the table, so leaving it out is reasonable.
- **TimesFM-2.5** is dominated by TimesFM-3.0 in every block (0.361 / 0.819 / 0.901 against 0.342 / 0.787 / 0.888).
- **Condition:** any label must name the foundation models it was tested against, and record RQ4-3.

### 4.2 C3 (required): TimesFM-3.0 licence wording and consequence

- The installed `timesfm` 3.0.2 metadata states that the 3.0 pretrained weights are "restricted to **non-commercial,
  non-production use**. Commercial or production use … is **not permitted**"
  (`sentinel2/…/timesfm-3.0.2.dist-info/METADATA:91-95`).
- The amendment quotes only the research permission (l.369-370). It must quote the non-production restriction too.
- **TimesFM-3.0 is a member of R4-S** (l.206-208), so an R4-S label describes a model that cannot be deployed in
  production, including the live trial (on hold). Disclose this in the label and any report.
  - Taking TF3 out of R4-S alone would make R4-S no longer a superset of REF-STACK. Keep it, and disclose.
- **The Moirai reasoning is inconsistent.** The amendment cites Moirai's CC-BY-NC licence as a reason to leave it out
  (l.380), having accepted an NC licence for TimesFM-3.0. Leave the licence out of the reasons; "weakest TSFM, not
  installed" suffices.
- **Install claims verified:**
  - `timesfm` 3.0.2 with `timesfm3` is installed in `sentinel2`.
  - The torch forecaster supports `past_future_covariates` (`timesfm3/torch/timesfm3_forecaster.py`).
  - The weights are not yet downloaded. E2 must pin the Hugging Face revision.

## 5. The Zenodo archive incident

**What the logs show** (`runlog/review_events.log:225`):
- M1 extracted only `results/*.csv|json`, the README, `data/site_table.csv` and `code/tsfm_infer.py`.
- No hourly file and no `window_metrics.parquet` were opened.
- The zip and the parquet were deleted. Their shas (`24eedd26…`, `d549db66…`) are in
  `scratchpad/zenodo_24892361/deleted_shas.txt`.

**What I verified:**
- **Remaining tree.** `scratchpad/zenodo_24892361/` holds exactly: the README (two copies), 10 `results/` files,
  `data/site_table.csv`, `code/tsfm_infer.py` and `deleted_shas.txt`. No `data/` hourly file and no zip or parquet.
  This matches the logged extraction pattern.
- **No copy elsewhere.** A filesystem search of `/tmp`, `/home/bcheng/STOCKHOLM` and `/shared/data03/bcheng` found:
  - no `wq-tsfm-bench` directory outside that path;
  - no `.parquet`, `.zip`, `.feather`, `.csv` or `.npz` created since 20:40 other than pytest fixtures of other
    workstreams.
- **No handling script.** No script in the shared scratchpad written since 20:30 references `zipfile`, `unzip`,
  `code_data` or the record ID, which suggests CLI extraction with patterns.
- **What this means.** These checks are **consistent with** "no hourly file read", but they **cannot prove it**: the
  zip is gone, and a member could have been streamed without extraction. The assurance rests on the logged statement,
  and no contradicting artefact exists.

**C4 (required): two derived remnants contain the 2 reserved IDs.** Checked by ID-pattern match only.
- `results/series.csv`: a one-column list of 264 `USGS-site|variable` series keys.
- `data/site_table.csv`: per-site name, state, area and train/test **coverage %**, which is data availability.
- Neither holds a label value, and the per-method result tables hold no reserved IDs.
- Nevertheless, "nothing derived remains" is not literally true. Either:
  - delete `series.csv` and `site_table.csv` and append their shas to `deleted_shas.txt`; or
  - keep them, disclose them in amendment §2, and keep them out of every loader. §10 already bars reading the archive.
- They sit in the session scratchpad, outside `sentinel_runs`, so they do not trip the pre-claim audit.

**Disclosure about my own reads.**
- I read the headers, line counts and the first lines of `series.csv` (series keys) to classify the remaining files,
  and cross-checked `table_main.csv` against the amendment. This updated the access times of those files at 21:04–21:05
  local.
- Access times therefore cannot be used to reconstruct M1's reads.

## 6. Budget arithmetic

| Item | Point | Low | High |
|---|---|---|---|
| Stage 1: A1 33 + A2 6 + A3 11 + A4 18 + A5 10 + A6 24 + A7 30 + A8 54 + A9 4 | **190** ✓ | **124** (stated 130; minor slip) | **361** (stated 360) |
| Stage 2: B1 75 + B2 30 + B3 22 + B4 26 + B5 4 | **157** ✓ | — | — |
| Total | **347** ✓, at the 350 cap with 3 GPU-h margin | — | — |

**The line bases are plausible:**
- **A1:** fold 2 has 258 of 285 boosters left (27 verified). Fold 2 has more fit sites than fold 1 (1,255 against 911)
  and fold 3 fewer (751). That gives about 13–19 GPU-h of fitting per fold once the about 10 GPU-h of load and forecast
  hold is moved to the CPU.
- **A2:** 90 LS boosters at about 0.05 GPU-h each.
- **A8:** about A1 per fold.
- **B4:** scaling 34.5 × 729/1,803 gives about 14 for Chronos-2, plus about 12 for TimesFM-3.0.

**C1 changes the total:** inherited 3-seed reference finals add about 104, for about **451**. The stage-2
re-projection rule (l.451-452) would catch this, but the point estimate should not leave out an inherited requirement.
R4-C (about 40) is correctly outside both stages.

## 7. Conditions, ranked

1. **C2.** RQ4-1 is implemented only as a new counts-only guard meeting §3.3 items 1–8. The counts row holds
   aggregates only, with no reserved IDs (§3.4). Refusal and mutation tests, review and stamp come before any touch of
   the locked tier.
2. **C1.** Learned-reference final seeds: either an explicit, named change to round-3 §6 for a lead ruling (with how
   reference seeds enter the gate), or the about 451 GPU-h budget with a cap decision.
3. **C3.** Quote the TimesFM-3.0 "non-commercial, non-production" restriction. Disclose that any R4-S label is
   research-only and non-deployable. Remove the licence from the Moirai reason.
4. **C4.** Delete or disclose the two Zenodo remnants holding reserved IDs (`series.csv`, `site_table.csv`).

**Non-blocking:**
- Correct the Stage-1 low total (124).
- Describe `398003051097` as the fold-2 scale-floor row of fit rows.
- Register any fold-1 development score of the new references or of R4-B before G-0 (development, disclosed).
- Define the M1-H3 look route in `newsite_guard` before G-1.

With C1–C4 met, I confirm that the amendment is ready for the lead's stamp, and that G-0 may run under it once E1–E4
are stamped and the exact-G counts row exists.
