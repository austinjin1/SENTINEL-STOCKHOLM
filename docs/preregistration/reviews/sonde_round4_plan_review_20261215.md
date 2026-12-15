# Independent review: M1 SENTINEL-Sonde round-4 plan (2026-12-15)

**Reviewer:** an independent reviewer agent (AI-assisted). It did not write the plan or the closing entry. Read-only,
except for this file.

**Under review:**
- `docs/plans/round4/M1_round4_plan.md`. The file changed while the review ran. This review is of the version with
  sha256 `6357ea0e5df65fdf4f13932578265855a82dede3ee5cfbd84b6837a83bd3fcd8` (20:50 local, 179 lines). The earlier
  version, `04da5c40…`, differed only in §3, the source-verification text. Line numbers below refer to `6357ea0e…`.
- `docs/preregistration/sonde_round3_deviations_close_20261215.md`, sha256 `6e11bb2a…`.

**Rules kept:**
- No label value of any candidate confirmatory set was read.
- Confirmatory-set figures are counts only: file listings, the `time_utc` index, and the per-hour reading-count
  columns `<var>_n`.
- No GPU. CPU work ran at nice 15 with 4 threads; no call ran over 10 min. No registry write.
- Scratch scripts are in the session scratchpad only.
- The development diagnosis CSVs (fold-1 OOF, already seen) were read to check the plan's numbers.

## Verdict: **PASS WITH FIXES**

The diagnosis is honest and matches its files. Within each fold, the early-stopping (ES) and out-of-fold (OOF) sets
are cleanly separated. An untouched, adequately powered confirmatory block exists: the locked new-site block.

As written, however, the plan is not stampable:
- it does not name its confirmatory block;
- it gates development on the same fold that designed the candidates;
- it rests R4-A on a code capability that does not exist;
- it silently drops the stamped rule for ensemble candidates (E2-H-B);
- it softens the seed rule;
- it has no configuration cap;
- its compute total leaves out every reference it requires.

Each of these can be fixed without a redesign. Fixes B1–B7 (§6) are required before the lead's stamp.

---

## 1. Leakage and adaptivity

### 1.1 ES rows against scoring rows: disjoint by site and basin group, not by time (verified)

Checked from `sentinel_runs/sonde/round3/folds.json` (0444; sha256 field `236091a6…`) and `sonde_split.json`
`basin_group`.

**Disjoint by site and by group.**
- For every fold, fit ∩ ES = fit ∩ OOF = ES ∩ OOF = ∅, by site and by basin group:
  - fold 1: fit/ES/OOF = 911/345/547 sites, 43/8/26 groups;
  - fold 2: 1255/201/347 sites, 43/8/26 groups;
  - fold 3: 751/143/909 sites, 44/8/25 groups.
- Basin groups are unions of whole HUC4s joined by flow edges (`sentinel/data/sonde_splits.py:49-59`). The ES/OOF
  separation therefore holds at the HUC4 level, which is the bootstrap's cluster unit.
- The ES groups are drawn only from in-fold groups (`sentinel/models/sonde_r3/folds_r3.py:37-45`).

**Not disjoint in time.** Fit, ES and OOF rows all lie in WY2008–2023 (amendment §6,
`sonde_round3_amendment.md:458-460`). The stack learns its weights in the same calendar years, and so the same
weather regimes and GEFS error regimes, as it is scored in. The new-site primary test is also contemporaneous, so
this matches its design. It does not test the temporal extrapolation that the S-T sensitivity, a WY2024–25 block or a
WY2026 block would test (§2).

**ES rows are a thin base for 285 weight vectors.**
- There are only 6–8 basin groups per variable per fold. Sites with ≥ 60 data days in WY2008–23, counts only:

  | Fold | temperature (sites / groups) | SC | DO |
  |---|---|---|---|
  | 1 | 284 / 8 | 146 / 7 | 111 / 6 |
  | 2 | 187 / 8 | 129 / 7 | 54 / 6 |
  | 3 | 92 / 8 | 45 / 7 | 38 / 6 |

- Per-(variable, lead, quantile) weights fitted on 6 clusters are weakly identified (plan l.122-125).

**The GBM's ES forecasts are not out-of-sample.**
- Each booster's stopping round was chosen on those very rows (`es_rows=b["rows"]["es"]`,
  `scripts/train/sonde_r3_cv.py:1036`).
- The GBM member therefore looks slightly better on ES rows than on OOF rows, which tilts the weights toward it. This
  works against the candidate, so it is not an inflation risk, but it is a bias.
- R4-C compounds this. The fine-tuned Chronos member selects checkpoints on held-out in-fold groups (amendment §8,
  `:482-483`). If those are the same ES groups, the weights are fitted on the rows that also selected the member.

**The plan's "never on OOF rows" (l.125) is the wrong way round.** The stamped ensemble procedure fits weights on OOF
predictions, cross-fitted on two folds and evaluated on the third (amendment §8, `:487-489`). Every member is
genuinely out-of-sample there, and about ⅔ of 1,803 sites are available instead of 8 groups.

**Recommendation (B3):**
- Fit the weights by the stamped cross-fit (folds j ≠ k → fold k).
- Use lead blocks or a pooled-quantile parametrisation (few parameters).
- Freeze the G-1 weights from all three folds' OOF rows in the freeze record.
- ES-only fitting may remain a pre-declared sensitivity.

### 1.2 R4-A's premise "the stamped code can produce ES-row forecasts" is false

- `phase_gbm` forecasts only `b["rows"]["oof"]` (`scripts/train/sonde_r3_cv.py:1096-1097`). No path writes ES-row
  forecasts.
- The code on disk is the entry-24 state, which is **not stamped** and is held by the lead's instruction (close
  `:29-31`).
- R4-A therefore needs new code and a code-pin entry, whichever fitting rows are chosen. The plan must say so
  (l.126-127).

### 1.3 Can G-0 be met by selection on the design data? Yes, partly. Gate on fresh folds (B2)

**Every R4 design choice comes from fold-1 OOF.** This covers the two-regime reading, the members (Chronos cov and
uni), lead-wise weighting, R4-B's residual target and the "optional affine recalibration". G-0 is then evaluated on
"folds 1–2" (l.141), so fold 1 is both design data and gate data.

**Noise scale.**
- With about 20–26 OOF groups per fold, the HUC4-cluster SE of a median per-site skill is about c/√G: 0.044/√25 ≈
  0.009 for temperature and 0.055/√20 ≈ 0.012 for DO (c from amendment `:166-169`).
- The +0.02 margin is therefore about 1.7–2 SE per cell.
- G-0 is passed by any of R4-A, R4-B or R4-C and their variants (cov or uni members, affine on or off, quantile or
  anomaly features). The maximum over about 6 correlated variants can add about 1 SE of optimism on the design fold.
- The conjunctive "every (variable, lead)" condition (15 cells) offsets part of this, but not on the cells that drive
  the decision. At 24–72 h the margin over the GBM is the whole question (plan l.156-159).

**Fold 2 and fold 3 are still unscored.**
- No fold-2 score was computed or read (close `:42-46`), and nothing ran on fold 3 (close `:47`;
  `sentinel_runs/sonde/round3/fold3/` is empty).
- The Chronos per-site files cover fold-2 and fold-3 sites, but no fold assembly or score exists (close `:48-51`).
  `segments.jsonl` holds only timing and row counts.

**Recommendation (B2):**
- Fold 1 is design data only.
- G-0 is decided on folds 2 and 3, pooled: about 50 groups for temperature and 32 for DO. Every choice (members,
  weight parametrisation, affine on or off, R4-B feature form, configuration list) is frozen in a code-pinned spec
  before any fold-2 or fold-3 score is computed.
- The close entry's licence that fold-2/3 outputs "may be used for round-4 diagnosis" (close `:52-53`) is narrowed
  until then: no fold-2 or fold-3 score is computed before the G-0 spec is pinned.
- If the fold-2/3 GBM cost forces a single fresh fold, use fold 3 (the largest OOF: 909 sites).

### 1.4 Other leakage checks (no issue found)

- **Chronos-2-cov past covariates** use observed weather through day d − 1 only, never same-day weather
  (`sentinel/models/sonde_r3/chronos_h3.py:31-33, 54-60`). R4-B's "issue time only" claim (l.133) holds for the
  Chronos inputs.
- **Chronos per-site issue dates** span 2009-11-11..2023-09-23 across all 1,803 pool sites (`dates` key only). No
  WY2024–25 issue was forecast.
- **The diagnosis scripts** score exactly the rows they say they do.
  - Minor: they do not apply the stamped ≥ 30-scored-rows site rule. They count 282 SC sites and 139 DO sites, where
    S-1 has 281 and 138 (`by_var_lead.csv` against registry `457d184a5b32` and `a81eae81b9ec` `extra.per_lead`).
  - The pinned re-run (plan §7.1) must reproduce the S-1 per-lead values exactly as a parity check.

## 2. Untouched confirmatory data (counts only)

### 2.1 What is genuinely untouched

| Candidate block | Status | Evidence |
|---|---|---|
| **New-site block** (729 sites; M1-H3 primary 644 = 729 − 85 hard) | **Untouched** | One `lock` entry only in `processed/sonde_newsites/lock_log.jsonl` (2026-11-10, content pin `e615a10c…`). `reserved.preclaim_audit()` since 2026-11-09 (CPU, run here): **0 registry hits, 0 run-record hits**. folds pool ∩ new sites = 0. Chronos per-site files ∩ new sites = 0 in all 9 directories. |
| Pool (train/val-role) sites × WY2024–25 | Not scored by any registry row found. **No round-3 tier data**: the round-3 pull stops at 2023-09-30 (amendment `:54`; every one of its 1,409 files ends ≤ 2023-10-01 UTC). | Only the old tier (`processed/sonde_hourly`) has WY2024–25 rows at pool sites. It is the "seen × Test-A" cell of the original M1 protocol (`sonde_m1_protocol.md:9`), which is unscored but reserved to that track's single look. |
| Test-role sites × WY2008–2023 ("unseen × train-period") | Never trained on (amendment §5.1 `:421-424`), not scored | An original-track cell (`sonde_m1_protocol.md:9`); underpowered (below) |
| Test-role sites × WY2024–25 | **Exposed** | M6/test (claim `edab81ab9552`) and EW-v2 Test-A (`cf8a1398e36f`), amendment §11 `:546-556` |
| All sites × WY2026 (`test_b`, 2025-10-01..2026-09-30) | Untouched, but not ready | The old tier has rows to 2026-10-23, of unchecked approval status. GEFS points stop at 2025-09 (amendment `:429-431`). It is the original track's Test-B. |

**Housekeeping finding.**
- 27 of the 729 reserved new sites have files in the shared old hourly tier (`processed/sonde_hourly/sites` and
  `sonde_hourly_refresh_20261108/sites`). They are among the 41 files there whose sites are not in `sonde_split`.
- None reached any fold or Chronos file. Any new round-4 loader (ES-row forecasts, a WY2024–25 build) must call
  `reserved.assert_no_reserved`, as `folds_r3.py:34` does.

### 2.2 Counts and power with the stamped MDE method

Amendment §2.6 (`:161-172`) applies to Sonde:
- MDE = 1.974·c/√G, with G = HUC4 units and icc = 1.0;
- c: temperature 0.044, SC 0.045, DO 0.055;
- δ\* = 0.015 (`:144`);
- G_min: temperature 34, SC 36, DO 53.

| Block | Temperature: sites / G / MDE | SC | DO | Confirmatory? |
|---|---|---|---|---|
| **New-site primary, planning counts** (amendment `:177-181`) | 278 / 73 / 0.010 | 263 / 66 / 0.011 | 118 / 50 / 0.015 (projection 60 → 0.014) | T, SC yes; **DO borderline** (exact G needed) |
| New-site S-T (issues ≥ 2023-10-01) (same table) | 182 / 57 / 0.012 | 174 / 55 / 0.012 | 77 / 38 / 0.018 | T, SC yes; DO no |
| Pool × WY2024–25, old tier, ≥ 60 data days (my count) | 387 / 75 / 0.0100 | 349 / 72 / 0.0105 | 311 / 69 / 0.0131 | All three by count, but seen sites |
| Same, ≥ 365 data days | 366 / 73 / 0.0102 | 326 / 67 / 0.0109 | 285 / 65 / 0.0135 | All three |
| Test-role × WY2008–23, ≥ 365 days | 200 / 29 / 0.016 | 194 / 28 / 0.017 | 168 / 26 / 0.021 | **None** (G < G_min) |
| WY2026, pool + test, any approval status, ≥ 60 days | 511 / 97 / 0.009 | 467 / 90 / 0.009 | 402 / 86 / 0.012 | Not available now (GEFS, approval) |

**The exact G has never been computed.** The registry has no Sonde counts row: the `sonde_r3/*` experiments are
`codepin`, `folds`, `rnh_equivalence`, `s1`, `scale_floor`, `step1_deviation` and `tier_manifest` only. The §2.6
mechanical rule (`:183-185`) must run before any freeze.

**Recommendation (B1).** The plan names the confirmatory block now, before any G-0 number:
- **the locked new-site block, M1-H3 primary population (644)**, with the stamped §2.2–§2.6 machinery: exact G
  counts row, DO confirmatory only if G ≥ 53, S1b and S-T sensitivities;
- the lead ruling RQ-4 coupling, "M1-N DV descriptive in the same single joint look; one unsealing of the block"
  (`sonde_round3_lead_rulings.md:25-26`), must be restated for round 4.

Pool × WY2024–25 is a reasonable second, temporal check, but it needs a lead ruling releasing the original track's
"seen × Test-A" cell. It would be descriptive unless pre-declared with its own Holm family.

**Chronos-2 contamination risk.**
- The Chronos-2 arXiv abstract (2510.15821, submitted 2025-10-17) describes synthetic multivariate training data and
  does not list its real corpora.
- Because Chronos-2 is a member of the candidate, M1 should confirm from the paper's data section that no USGS
  NWIS water-quality series are in its pretraining corpus.
- The S-T sensitivity (and WY2026 later) is the cleanest guard.

## 3. Comparators

### 3.1 Published sources (spot-checked 2026-12-15)

| Source | Exists? | What the plan says | Check |
|---|---|---|---|
| Padrón, Zappa, Bernhard & Bogner 2025, *HESS* 29:1685–1702 | Yes (hess.copernicus.org) | TFT, 54 Swiss stations, 1–32 d, mean CRPS 0.70 °C (0.38 at 1 d); RNN-ED 0.74, NHITS 0.75, RF 0.80 | Daily maximum, 54 stations, 32 d, RF 0.80, RNN-ED 0.74 and NHiTS 0.75 are confirmed. TFT 0.70 is confirmed in the EGUsphere preprint; I could not confirm it from the final-article snippet. Cite the final paper's table. |
| Zwart et al. 2023, *Front. Water* 5:1184992 | Yes | LSTM/RGCN ± EnKF, GEFS v12, 70 segments, 0–7 d, 1-d CRPS 0.83 / RMSE 1.49 °C, 90 % coverage 88–90 % (gauged), 65–67 % (ungauged) | **All confirmed** from the article text |
| Zwart et al., *JAWRA* 59(2):317–337, doi:10.1111/1752-1688.13093 | Yes | Abstract figures | Title and venue confirmed |
| Smith et al. 2024, *ES&T* 58(42):18822–18833 | Yes (PMC11500705) | Daily spatial hindcast; RF KGE 0.67 against RGCN 0.64 | **Confirmed**, including "hindcast, not forecast" |
| Zenodo 10.5281/zenodo.24892361 | Yes (Raszka, Grycz, Pati; v1, 2026-12-06) | "No paper or numbers are posted yet" (l.97-99) | **Inaccurate.** The record ships per-window metrics (CRPS, MAE, coverage) and aggregated result tables for 17 methods inside its archive. LightGBM forecasts are not included. It also benchmarks Chronos-Bolt, TimesFM, Moirai 2.0 and TiRex-2. M1 should read its aggregated tables (external data, no Sonde label involved) before the stamp. |

**The strongest reference is identified correctly in substance.**
- No published method matches the task.
- The temperature cell's mandatory published comparator is Padrón's TFT, re-run on our split (lead ruling S1,
  `sonde_round3_lead_rulings.md:34-36`; comparator table `docs/plans/round3/M1_comparator_table.md:26`).
- The empirical strongest references are our own GBM-hourly and Chronos-2 runs.

**The Zenodo benchmark matters at 6–12 h.** There the reference is a zero-shot foundation model, and the benchmark
suggests other TSFMs (TimesFM, TiRex, Moirai 2.0) may beat Chronos-2.
- The original M1 primary included zero-shot TimesFM-2.5 among the references (`sonde_m1_protocol.md:11`).
- Round 3 kept only Chronos-2.
- Either add TimesFM-2.5 zero-shot (code exists: `sentinel_runs/sonde/full_pred_timesfm25_val`) at least as a 6–12 h
  reference, or record why not (B6).

### 3.2 Are the references weakened? Partly (B5)

**GBM.**
- G-0 lists only GBM-hourly Q19 (l.144). The stamped reference is GBM-hourly in configurations Q19, Q and LS, with the
  best taken (amendment `:194`, `:209`; comparator table `:21`).
- Restore Q and LS. Q reuses Q19's boosters. LS needs two boosters per unit.

**Learned references never run.** MF-LSTM, LSTM-hourly, R-NH and the Padrón TFT have no fold output, because S-1
stopped round 3 first. They are listed (l.144-145) but have **no compute line** (§5).
- Each gets 2 configurations (amendment `:209`). A reference that is listed but not run is a weakened reference.

**Persistence and climatology.**
- They are listed, but the diagnosis script says climatology "needs the stamped climatology product" and was not
  scored (`scripts/eval/sonde_r4_diag_gbm_vs_hx.py:12`).
- Hourly persistence, diel persistence and hourly climatology are stamped references (amendment `:193`). Name all
  three.

**The E2-H-B rule is dropped.**
- The stamped rule says that when an ensemble is the candidate, the matched baseline-only ensemble joins the
  worst-case reference set (amendment §8 `:491-496`, "X8, A5").
- R4-A is an ensemble, and both of its members are themselves references. Its scientific content is the learned,
  lead-wise weighting.
- The reference set must therefore include at least:
  - (i) the **unfitted equal-weight quantile average** of the same members, since the plan's own diagnosis shows this
    is already strong (l.48-53);
  - (ii) the **E2-H-B analogue**: the identical weighting rule applied to all baseline members (GBM Q19/Q/LS,
    Chronos-2 uni/multi/cov, R-NH, LSTM-hourly, MF-LSTM, Padrón TFT for temperature).
- Without these, a G-1 pass shows only that combining two references beats each alone. The forecast-combination
  literature expects that; it is not a SOTA method.

**Claim wording.** Any label must say "a combination of published and baseline forecasters". It carries no novelty
claim (compare the S-2 logic, amendment `:471`).

### 3.3 "Strongest reference per lead" without selection bias

**The gate formula is ambiguous.** "The lead-wise maximum over [references]" (l.144) could be read as "pick the
reference with the best CRPS, then compute skill against it".
- Median per-site skill is not transitive across references, so that reading can miss the reference that is worst for
  the candidate.
- The stamped statistic is skill against **each** reference separately, with the minimum deciding (amendment §2.3
  `:121-122`, L2).
- Write G-0 and G-1 as min over references r of median_site_skill(candidate, r) ≥ 0.02 (G-0) or lower bound > 0
  (G-1), with the full reference list enumerated in both gates.

**That definition is selection-safe.** A minimum over references on the same rows is conservative: noise in the
references raises the bar.

**Do not prune the G-1 reference list using fold-1 rankings.** Plan l.112-115 summarises fold-1 winners. If those
rankings were used to drop references from G-1, that would be selection. G-1 says "each reference" (l.150) but does
not enumerate them; enumerate them.

## 4. Bar lowering against `docs/plans/sota_campaign.md`

`sota_campaign.md` is mode 0444 with sha256 `3b2261fe…`, matching the pin in `RESERVATIONS_ROUND3.md:4`.

| Requirement (`sota_campaign.md`) | Plan | Finding |
|---|---|---|
| CI excluding 0 against the strongest published method and the strongest simple baseline; Holm (`:20-23`) | G-1 carries over §2.3 (l.149-152) | OK once the reference list is enumerated (§3.3) and E2-H-B / equal-weight are added (§3.2) |
| **At least 3 seeds** (`:24`) | "3 seeds **where the candidate has any**" (l.151) | **Softened.** GPU LightGBM is not refit-reproducible (ruling `59ef15b99591`; close `:55-66`), so the GBM member has run-to-run variation. The R4-A/B final GBM, and R4-C, must be refit 3× and the rule applied per seed as stamped (amendment `:131`). Delete the qualifier. (B4) |
| Single look at an unseen block frozen beforehand (`:25`); every track names its unseen block (`:30`) | "The lead specifies which: a locked time block or reserved sites" (l.147-148) | **Not named.** It must be fixed before any G-0 number, so the block cannot be chosen after development results are known (`:38`). (B1) |
| Configuration cap, all configurations counted (`:46`) | None | **Missing.** Every R4 variant counts: members, affine on or off, R4-B feature forms, R4-C full or LoRA. (B4) |
| Every track reported, wins and losses (`:39`) | Not stated | Add: G-0 failures are registered and reported |
| Diagnose before adding capacity (`:41`) | §2 does this | Good |
| Reserved blocks never used for training or tuning (`:91-92`; `RESERVATIONS_ROUND3.md:3-5`) | Not addressed for new loaders | See §2.1 housekeeping (27 reserved sites in the old tier) |

**Relative to round 3.**
- The G-0 margin of +0.02 is above δ\* = 0.015, so it is not lower.
- The pooled same-sign rule and B = 10,000 carry over.
- S-3 (viability) and S-2 (novelty) are not carried over, and should be: S-2's logic is what §3.2 asks for.

## 5. Compute and the entry-24 forecast-load fix

**GBM forecasting needs no GPU.**
- LightGBM inference runs on the CPU, and the entry-24 review measured that "the GPU sits idle during loading and
  forecasting": about 71 min of booster-key recomputation per segment, and 12–13 GPU-h held per fold and
  configuration (`reviews/sonde_r3_codepin24_review_20261215.md:54-58`).
- Booking "GBM ES-row forecasts … ≤ 15 GPU-h each" (l.165) mostly books idle card-hold.
- **Fix (B7):**
  - a forecast-only path that loads boosters by stored key and verifies the store sha (`gbm_store_sha`), without
    rebuilding the fit and ES matrices;
  - a zero-progress stop;
  - no GPU lock held during forecasting.
- This needs its own code-pin entry and review, and entry 24 itself must be stamped or superseded first. It is held
  now (close `:29-31`).

**The 200 GPU-h total is not credible as written.** Items that are absent or understated:

| Item | GPU-h | Source |
|---|---|---|
| Fold-2 GBM Q19 remaining plus fold-3 fit | about 20–25 per fold | fold 1 used 24.9 (close `:100`) |
| GBM Q and LS (if restored, §3.2) | LS needs new boosters | — |
| References never run: R-NH, LSTM-hourly, MF-LSTM | about 11 + 7 + 6 = 24 on CV | amendment `:579-581` |
| Padrón TFT | flagged at > 24 | `sonde_round3_lead_rulings_02.md:22` |
| Final 3-seed refits of each learned reference and member on all 1,803 sites | — | — |
| Chronos-2 zero-shot on the new-site block (729 sites × 9 combinations) | about 14 | scaling the 34.5 GPU-h for 1,803 sites (close `:99`) |

The round-3 program with the same references was re-projected at about 330 GPU-h, range 220–540 (rulings 05,
`sonde_round3_lead_rulings_05.md:3`). The Chronos zero-shot line alone overran its plan about 6× (6 → 34.5).

**Required (B7):**
- an itemised budget covering every reference and the finals;
- a stop-and-ask cap set at the stamp;
- GBM forecasting booked as CPU.

**Ordering.** R4-C runs "only if R4-A and R4-B fail G-0 at 24–72 h" (l.178). This is a sequential forking path,
which is acceptable only if R4-C counts in the configuration cap and its G-0 runs on the same fresh folds under the
same frozen spec.

## 6. Required fixes, ranked

**Blocking (before the stamp).**

1. **B1. Name the confirmatory block now:**
   - the locked new-site block, M1-H3 primary 644, sensitivities S1b and S-T;
   - the stamped exact-G counts row and the DO G ≥ 53 rule;
   - the M1-N coupling (RQ-4);
   - optionally pool × WY2024–25 as a pre-declared secondary, only with a lead ruling releasing the original-track
     cell.

   (§2; plan l.147-148)
2. **B2. Gate on fresh folds.**
   - Fold 1 is design data only.
   - G-0 is decided on folds 2 + 3, under a spec and code pin frozen before any fold-2 or fold-3 score.
   - Narrow the close entry's diagnosis licence accordingly.

   (§1.3; plan l.141; close `:52-53`)
3. **B3. Fit the stack weights by the stamped cross-fit on OOF rows**, with a low-dimensional parametrisation and the
   G-1 weights frozen in the freeze record. Correct the false claim that stamped code produces ES-row forecasts, and
   plan the code-pin entry. (§1.1–1.2; plan l.125-127; `sonde_r3_cv.py:1096-1097`)
4. **B4. Rules.**
   - Delete "where the candidate has any". The GBM is non-deterministic, so 3 refits are the seeds.
   - Add a configuration cap counting every R4 variant.
   - Register and report every G-0 outcome.

   (§4)
5. **B5. Restore the full reference set.**
   - GBM Q19, Q and LS.
   - Hourly persistence, diel persistence and hourly climatology.
   - R-NH, LSTM-hourly, MF-LSTM and the Padrón TFT, all actually run with 2 configurations each.
   - **Add the equal-weight average and the E2-H-B-analogue stack** (amendment §8).
   - Define the gate as the minimum over references of per-reference median skill, with the list enumerated in G-0
     and G-1.

   (§3.2–3.3)
6. **B6. Literature.**
   - Correct the Zenodo statement: metrics are posted in the archive. Read its aggregated tables before the stamp.
   - Decide, and record, whether TimesFM-2.5 or another zero-shot TSFM joins the 6–12 h references.
   - Confirm the Chronos-2 pretraining corpus has no USGS water-quality series.

   (§3.1, §2.2)
7. **B7. Compute.**
   - An itemised budget including the references, the finals and new-site Chronos.
   - A stop-and-ask cap.
   - A CPU-only forecast-only booster load with a zero-progress stop, and entry 24 stamped or superseded first.

   (§5)

**Non-blocking.**

8. Apply the stamped ≥ 30-row site rule in the diagnosis re-run, and require byte-level parity with S-1's
   `extra.per_lead` (§1.4).
9. Plan l.46-47: Chronos coverage is 0.79–0.91, not 0.83–0.91. The uni and multi modes reach 0.794 and 0.805 at
   temperature 72 h (`round4_dev/diag_fold1/by_var_lead.csv`). This does not change the finding.
10. New round-4 loaders call `reserved.assert_no_reserved`. 27 reserved sites sit in the shared old hourly tier (§2.1).
11. If the stack takes on R4-C's fine-tuned member, its checkpoint-selection groups must be disjoint from the
    weight-fitting rows (§1.1).

## 7. What was checked and how

**Files read:**
- the plan, both versions;
- the close entry;
- the round-3 amendment (0444);
- `sota_campaign.md` (0444) and `RESERVATIONS_ROUND3.md`;
- `sonde_split.json` (keys, roles, time blocks) and `folds.json` (site lists, groups);
- `sonde_newsites_list.json`, `sonde_newsites_tiers_v2.json` (structure and counts) and the new-site `lock_log.jsonl`;
- the comparator table, lead rulings S1, 02 and 05, and the entry-24 review;
- `sonde_m1_protocol.md` (cells);
- the code: `sonde_r3_cv.py` (GBM phase), `gbm_hourly.py` (`predict_all`), `folds_r3.py`, `sonde_splits.py`,
  `reserved.py`, `chronos_h3.py` and both diagnosis scripts.

**Registry rows read:**
- the S-1 rows `46e0308b51c8`, `457d184a5b32` and `a81eae81b9ec`, including `extra.per_lead`;
- the experiment counts of all M1 rows since 2026-12-07;
- the new-site look search: only the IV-rule rows, which are on train-role and dev splits.

**CPU computations** (scratchpad scripts; counts only):
- fold disjointness;
- the Chronos site and date coverage;
- `reserved.preclaim_audit()`;
- per-block site and HUC4 counts from `time_utc` and `<var>_n` only (HUC4 from `processed/sites/sites.parquet`);
- the ES/OOF per-variable counts.

**Web:**
- the HESS article page and search snippets for Padrón 2025;
- the full text of Frontiers 1184992;
- PMC11500705 (Smith 2024);
- the Zenodo record 24892361;
- the arXiv abstract 2510.15821.
