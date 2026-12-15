# M1 SENTINEL-Sonde, round 4: amendment (pre-review draft, 2026-12-15)

**Author:** the M1 workstream agent (AI-assisted).

**Status:** P3-1 pre-review, revision 4 (the lead's ruling on the revision-3 review, M-1..M-6), after the reviewer's
confirmation with conditions
(`reviews/sonde_round4_amendment_confirm_20261215.md`). It is pinned by `sonde_round4_code_pins_v3.json`. Next come the independent reviewer's
confirmation and then the lead's stamp. **No G-0 number exists. Nothing in this file has been run on folds 2 or 3.**

**Answers to:**
- the plan review `reviews/sonde_round4_plan_review_20261215.md` (PASS WITH FIXES);
- lead ruling 01 `sonde_round4_lead_ruling_01_20261215.md` (row `d2f3cf9ebf9b`).

**Replaces:** `docs/plans/round4/M1_round4_plan.md` (sha256 `6357ea0e…`) for every rule. The plan's §2 diagnosis and §3
sources stay as the record of what motivated this file.

**Inherits:** every rule of the stamped round-3 amendment (`sonde_round3_amendment.md`, sha256 `dc87b5db…`) that this
file does not change. Each change below names the section it amends.

---

## 0. State at the time of writing (facts, no new result)

**Round 3** is closed by S-1 (close entry `sonde_round3_deviations_close_20261215.md`).

**Fold 1 (design data).**
- The SONDE-HX C1, GBM-hourly Q19 and Chronos-2 zero-shot fold-1 out-of-fold (OOF) rows have been scored.
- The plan's §2 diagnosis was made on them.
- The pinned re-run of the diagnosis registered 60 development rows (`sonde_r4/diag_fold1`, pin row `67514a1223e1`).
- The blend re-run was stopped before it registered anything, and the R4-A screen never ran.

**Folds 2 and 3: never scored**, before S-1 or since.
- **Fold 2:**
  - The SONDE-HX C1 OOF predictions were written at 19:44Z on Dec 14 and never scored. No log or registry row holds a
    fold-2 OOF metric. Fold 2's only registry row is `398003051097`, the `sonde_r3/scale_floor` row of fit rows
    (floors, pooled SD, |z| maxima). It holds no OOF metric.
  - GBM-hourly Q19 has 27 of 285 boosters, with no forecast.
- **Fold 3:** empty.
- **Chronos-2 per-site files:** they cover fold-2/3 sites, but nothing assembled or scored them.

**The lead's withdrawal of the fold-2/3 diagnosis licence** (ruling 01, B2) is therefore met with nothing to undo.

**Round-4 GPU-h used:** 0. The one GPU job (a fold-1 ES-row forecast) was stopped during its CPU build, before it took
a card.

**The R4-A development code is retired by this file:**
- `sonde_r4_gbm_es_forecast.py`, `sonde_r4_stack_screen.py` and `sonde_r4/stack.py` (ES-row weight fitting) stay
  pinned for provenance only;
- no G-0 or G-1 number comes from them (§5 replaces them).

---

## 1. What changed, by review item

| Item | Change | Section |
|---|---|---|
| B1 | The confirmatory block is named: the M1-H3 new-site primary population (644), under its stamped rules. Pool × WY2024–25 is not used. | §2 |
| B2 | Fold 1 is design data only. G-0 is decided on folds 2 + 3, pooled, with everything frozen here and in the pinned code entries before any fold-2/3 score. | §3 |
| B3 | Stack weights come from the stamped §8 cross-fit on OOF rows: per variable × lead block, on the simplex. They are never fitted on ES rows. | §5 |
| B4 | The seeds qualifier is deleted. A configuration cap of 5 is added. Every G-0 outcome is registered and reported. Every learned reference keeps 3 final seeds (C1). | §4, §7 |
| B5 | The full stamped reference set, each with a compute line, plus two equal-weight averages and the E2-H-B-analogue stack. The gate is the minimum over references, with the list written out. | §6, §7 |
| B6 | Zenodo 24892361 read. TimesFM-3.0 zero-shot (uni and cov) joins at every lead. TiRex-2, Moirai 2.0 and TimesFM-2.5 are not added, with reasons. The pretraining corpora are disclosed. | §8 |
| B7 | Budget rebuilt: 460 GPU-h stop-and-ask (lead, C1), in two stages. GBM forecasting runs on CPU through a forecast-only load. Entry 24 is superseded for round 4. | §9 |
| Loaders | Every round-4 loader calls `reserved.assert_no_reserved` (done in the pinned code; see §10). | §10 |
| Non-blocking 8–11 | The diagnosis re-run applies the ≥ 30-row rule with exact S-1 parity (E1). Chronos coverage is corrected to 0.79–0.91. R4-C's checkpoint-selection groups are disjoint from the weight rows. | §3, §4, §10 |

---

## 2. Confirmatory block (B1; amends plan §5 G-1)

**The block** is the locked new-site block, M1-H3 primary population: 729 − 85 hard-tier sites = 644 (round-3
amendment §2.2). All its stamped rules apply unchanged:
- design-B reference windows;
- the S1b sensitivity (minus the 46 legacy-tier sites) and the S-T sensitivity (issues ≥ 2023-10-01), with equal
  prominence;
- the same-sensor count and its sensitivity;
- cells by site class, and streams only.

**Exact G.**
- **The bound definition (lead ruling on F1–F4, 2026-12-15, fixed before any count was computed): G is the number of
  HUC4 units with at least 30 scorable +72 h rows**, Approved values only, counts only. That is the rule the gate
  statistic scores by (§7), so the unit is defined by the rule it is scored by.
- It is computed by a script under `scripts/` and registered as a counts row **before any round-4 fit** (ruling 01,
  B1). The script refuses to run unless the lead authorisation record names `g_definition`, so the binding cannot be
  supplied after a count is seen.
- The two other readings considered (≥ 1 scorable +72 h row; round-3's planning rule of ≥ 395 observed hourly-days
  with an issue window > 0.25 yr) **may be computed and registered, each marked "descriptive, not the bound
  definition of G"**. They are not hidden and they are not live alternatives.
- §2.6 then applies mechanically: T needs G ≥ 34, SC G ≥ 36, DO G ≥ 53, or the variable is descriptive and leaves the
  Holm family before the look.
- **Blocked on access:** the per-site files are mode 000 and the `sites/` directory of each tier is 0300 (the tier
  directories themselves are 0775; lead erratum `ed19854a69e4`). Only `integrity.parquet` is readable, and it holds
  per-site row counts, first/last timestamps and per-column non-null counts. It has no per-day index, no design-B window and no
  approval codes. The exact G therefore needs a counts-only read of the locked files: the `time_utc` index, `<var>_n`
  and the `_prov` approval columns, never a value column.
- Today only the look's scorer can unlock (`lock_newsites.py`, `newsite_guard`). That path is not weakened or reused.
  RQ4-1 is approved in principle by the lead (2026-12-15) as a **new, separate counts-only function**. No round-4 fit
  starts before the counts row exists.

**The counts-only guard must refuse** (C2; confirmation §3.3–§3.4, exactly):
1. any column outside the exact allow-list. The list is `time_utc` plus columns matching
   `^(temp_c|spcond_uscm|do_mgl)_(n|prov)$` in full. `columns=None` and an empty projection are refused.
   **The projection is checked against the allow-list before any IO, and again inside the reader, and the returned
   columns must equal it** (lead ruling F3: a pre-read check against the *file schema* would itself be footer access,
   which refusal 3 forbids; the post-read equality check is what makes the allow-list binding rather than advisory).
   A variable absent from a file surfaces only as pyarrow's missing-field `ArrowInvalid`. **That catch is narrowed to
   the missing-field case by matching it explicitly, and every other `ArrowInvalid` propagates**, so a read error can
   never be converted into "variable absent" — a zero manufactured from a failure. The error text lists the file's
   column names and types, which is schema text carrying no values, and the guard never logs or re-raises it;
2. every tier except `hourly`: no `dv` and no `daily_iv`;
3. any parquet footer or statistics access, in the enforceable sense (lead ruling F2, M1's wording accepted
   verbatim): it **"creates, returns or logs no footer, metadata, schema or statistics object; the reader's internal
   footer parse is unavoidable"**. Any parquet reader must parse the footer to locate the column chunks, including the
   `pyarrow.parquet.read_table(path, columns=<allow-list>)` this list prescribes, which is the only parquet call in
   the module. Nothing beyond column names is printed. **A prohibition is specified against what the code may hold,
   not against what a library does internally**, and it is evidenced by an AST scan banning those names, by exactly
   one `pq` call, and by a completing run with `ParquetFile`, `read_metadata`, `read_schema` and `ParquetDataset` all
   patched to raise;
4. any per-hour return, cache or write. It returns only per-(site, variable) integers or dates (days with data, window
   start and end, scorable issue days, scorable +72 h rows) and the per-variable G;
5. any site not on the sha-pinned new-site list. Paths are built from that list only, and the directory is never
   listed. (Lead ruling on revision 3, M-5: this wording governs. The confirmation's "any non-reserved or unknown
   site" is superseded for this refusal.);
6. a run without a lead-written authorisation record pinning the counts script's sha, or a second run without
   re-authorisation (both runs reported);
7. a run while any look claim is open, an open claim being a `CLAIM.json` without `SCORED.json` or `ABORTED.json`
   (in any `sonde/looks/*/` directory and in every `newsite_guard.LOOK_DIRS` directory);
8. any content change, checked by a **by-name `os.stat` snapshot** — mode, size and `mtime_ns` of every pinned-site
   file across all three tiers, plus the sha256 of the two readable files (`manifest.json`, `integrity.parquet`) —
   taken before and after and required to match. Nothing is listed and nothing is read (lead ruling F1).
   - **It is NOT a content hash, and is disclosed as such here and beside any counts row.** It detects a change of
     mode, size or mtime and would not detect a content change preserving all three. That is adequate against the
     threat it guards — modification by this run — and inadequate against a deliberate forgery.
   - **Why the stamped pin cannot be re-verified here:** `newsite_guard.content_sha256` enumerates each tier's
     `sites/` directory and reads every file end to end, which refusals 2, 1 and 5 forbid. Worse, `glob` on a 0300
     directory **returns nothing without raising**, so a literal implementation would hash an empty list and report
     success. `manifest.json` carries only the aggregate pin, with no per-file shas.
   - **The vacuity trap is closed by assertion:** the snapshot derives its expected file list from the sha-pinned site
     list and **refuses if the observed count is zero or differs from the expected count**. A test plants an empty
     result and asserts refusal.
   - **Authoritative content verification stays with the look's own scorer, under its claim**, where reading is
     legitimate. This check does not discharge it.
   - Each file is unlocked just in time (0400), read and relocked to 000 in a `finally`; the `sites/` directories stay
     0300. Each unlock and relock goes to `lock_log.jsonl`. A crash leaves at most one file at 0400, which the next
     run's straggler check detects and relocks.

**The counts row holds aggregates only:** per variable G, sites, and the S-T and S1b counts, with **no site ID**. That
way it cannot trip `reserved.preclaim_audit`. Any per-site detail goes only to a location the audit does not scan, with
its sha in the row.

The guard comes with a refusal test for each of 1–8, including the three the F1–F4 ruling requires (an empty
snapshot refused, a non-missing-field `ArrowInvalid` not swallowed, and every `read_table` call carrying an
allow-listed projection), and mutation tests, in a scratch copy only. It is then pinned, reviewed and stamped before
it touches the tier.

**M1-N coupling (round-3 lead ruling RQ-4, restated):**
- M1-N DV is descriptive only and is scored in the same single joint look as M1-H3.
- There is one unsealing of the block. If the look scores M1-H3 without M1-N, any later M1-N result on the block is
  descriptive only.

**Not used:**
- pool sites × WY2024–25: the original track's "seen × Test-A" cell, not released;
- test-role cells (exposed or underpowered);
- WY2026 (not ready).

**Disclosure (B6 finding).**
- Two of the 66 sites in the Zenodo 24892361 benchmark are in the reserved new-site block (counted by ID only). That
  archive ships processed hourly data for all 66 sites.
- M1 opened only its results tables, README, site table (coverage %) and inference script. It then deleted the archive
  and the per-window metrics file from its scratch space.
- No round-4 loader may read that archive (§10).

---

## 3. Development data and the G-0 folds (B2; amends plan §5 G-0)

**Fold 1 is design data only.** The two-regime reading and every choice in §4–§7 came from it.

**G-0 is decided on folds 2 + 3, pooled:**
- fold 2 has 347 OOF sites and fold 3 has 909, with disjoint sites and basin groups;
- about 50 HUC4 groups for temperature and 32 for DO (review §1.3).

**Frozen before any fold-2/3 score:**
- this file;
- the code entries E1–E4 of §10, each P3-1 pinned, independently reviewed and stamped;
- the G-0 scorer.

**What may happen on folds 2/3 before the G-0 run:**
- fits that use only their own in-fold fit and ES rows (as in round 3);
- forecasts on their OOF rows.

**What may not happen before the G-0 run:**
- no OOF metric of any model on folds 2/3 (no CRPS, loss, coverage, skill or diagnostic);
- no stack weight fitted on fold-2/3 rows outside the single pinned G-0 run.

**The G-0 run.**
- It is one registered process, run once. It fits the cross-fitted weights (§5), scores every candidate and reference
  on folds 2 + 3, and registers every outcome.
- If it fails for a technical reason after scoring has started, it is re-run once from the same pin and both runs are
  reported.

**If fold-2/3 GBM cost forces a single fresh fold:** use fold 3 (909 OOF sites), declared before any fold-3 score, and
reported as a deviation.

**Diagnosis code fix (non-blocking item 8).**
- The E1 diagnosis re-run applies the stamped ≥ 30-scored-rows site rule.
- A test requires its fold-1 per-lead values to equal S-1's `extra.per_lead` (rows `46e0308b51c8`, `457d184a5b32`,
  `a81eae81b9ec`) exactly.
- It runs on fold 1 only.

**Correction (non-blocking item 9):** Chronos-2 5–95 % coverage on fold 1 is 0.79–0.91, not 0.83–0.91.

---

## 4. Candidates and the configuration cap (B4; amends plan §4)

**R4-A as a candidate is dropped.** A combination of reference forecasters is itself a reference (review §3.2). The
lead-wise stack of baseline members is now the reference **REF-STACK** (§6).

**R4-B: GBM-hourly with Chronos-2 features.** It is the one new forecaster.
- **Model:** LightGBM, one model per variable × lead, with the frozen recipe G-5 and the round-3 §4.1 feature list
  unchanged.
- **Added features:** the Chronos-2-cov zero-shot quantiles at the target lead, at levels 0.05, 0.25, 0.5, 0.75 and
  0.95, in model space. They are issue-time inputs only, from the existing per-site files.
- **Target:** y − (the Chronos-2-cov median), in model space, with 19 quantile boosters. The forecast quantiles add the
  median back.
- **One feature form only**, fixed here. No anomaly variant and no affine recalibration.
- **Seeds:** GPU LightGBM refits are not reproducible (ruling `59ef15b99591`), so each refit is a seed. At G-0 there is
  one fit per fold. At G-1 there are 3 final refits, with the rule applied per seed (round-3 amendment §2.3).

**R4-S: the §5 stack of every baseline member plus R4-B.**
- Same rule, same lead blocks, same cross-fit as REF-STACK.
- Its matched control is REF-STACK (the E2-H-B analogue). REF-STACK is in its worst-case reference set.
- **Label wording, if it ever passes:** "a combination of published and baseline forecasters with a GBM–foundation-model
  hybrid". No novelty claim beyond the hybrid member.
- **Research-only (C3).** TimesFM-3.0 is an R4-S member, and its weights are licensed for non-commercial,
  non-production use only (§8.1). Any R4-S label is therefore research-only, and the model is not deployable (including
  the live trial). The label and every report say so.
- Any label names the foundation models it was tested against, and records RQ4-3.

**R4-C (conditional): Chronos-2-cov fine-tuned, full and LoRA** (round-3 §8 member, `inner_val=True`).
- It enters only as a further R4-S member.
- It runs only with a lead OK after G-0, and only if R4-B and R4-S fail G-0 at 24–72 h. That OK is a cap decision
  (§9).
- If it runs, its G-0 is on the same folds 2 + 3 under the same frozen rules, by an addendum pinned before any R4-C
  fold-2/3 score.
- Its checkpoint-selection groups are in-fold ES groups. They are disjoint from every OOF row used for weights (review
  item 11).
- **Kill rule:** it must beat Chronos-2-cov ZS by ≥ 0.005 out-of-fold on every variable, or it is dropped (round-3 §8).

**Configuration cap: 5** (`sota_campaign.md` rule 6). Every configuration is counted:

| # | Configuration |
|---|---|
| 1 | R4-B |
| 2 | R4-S |
| 3 | R4-C full (conditional) |
| 4 | R4-C LoRA (conditional) |
| 5 | Reserve: a failed-run repeat only, logged |

**Dropped:**
- further SONDE-HX work;
- R4-A's ES-row fitting;
- per-quantile weights;
- the affine recalibration;
- the anomaly-feature variant of R4-B.

---

## 5. Stack weights (B3; uses round-3 amendment §8)

**Members.** The members of REF-STACK are every baseline configuration that yields 19 quantiles on the scored rows:
- GBM-hourly Q19, Q and LS;
- LSTM-hourly h128 and h256;
- R-NH CMAL-128 and Q-256;
- MF-LSTM default and 2×;
- Padrón TFT P1 and P2 (temperature only);
- Chronos-2 ZS uni, multi and cov;
- TimesFM-3.0 ZS uni and cov.

R4-S has the same members plus R4-B.

**Combination.** Vincentization in **original units**:
- each member's quantiles are plausible-clipped, sorted and back-transformed, exactly as the S-1 scorer does;
- the combined forecast is Σ w_m q_m.
- The CRPS of a combination is then convex in w, because the pinball loss is piecewise linear in the combined quantiles.

**Parameters.** One weight vector per **variable × lead block**: {6, 12} h and {24, 48, 72} h. The weights are
non-negative and sum to 1. With 16 temperature members (14 for SC and DO) that is at most 2 × 16 weights per variable, and no per-quantile
weights.

**Criterion.** The mean over sites of the per-site mean CRPS (19-level pinball, the S-1 scorer's `pinball_crps`), on
the fitting rows.

**Solver.** Deterministic exponentiated-gradient mirror descent on the simplex:
- float64, start at equal weights, 2,000 iterations, step 0.5/√t, using the subgradient of the convex criterion;
- the result is the iterate with the lowest criterion;
- if that criterion is above the best single vertex's or the equal-weight point's, that point is used instead;
- weights are rounded to 1e-4 and renormalised.

**Cross-fit (round-3 §8, stamped):**
- the weights used to score fold k are fitted on the OOF rows of folds j ≠ k;
- for G-0: fold 2 is scored with weights from folds 1 + 3, and fold 3 with weights from folds 1 + 2;
- fold 1's OOF rows are fitting rows only;
- no row is in both the fitting rows and the scored rows of one evaluation, and the folds' sites and basin groups are
  disjoint.

**G-1 weights** are fitted once on the OOF rows of all three folds and written into the freeze record.

**Common rows.** A (site, issue, lead) row is used only if every member and every reference has a finite forecast and
the label is finite. The dropped rows are counted per model (round-3 §2.8).

**ES rows** play no part in weights.

---

## 6. References (B5, B6; amends plan §5 and round-3 §2.7)

Every reference below is **run**, not only listed, on folds 1–3 OOF rows. Each configuration is a separate reference in
the worst case: no best-of selection step and no pruning by fold-1 rank.

| Id | Reference | Configurations | Compute line (§9) |
|---|---|---|---|
| P-H | Hourly persistence | 1 | CPU |
| P-D | Diel persistence | 1 | CPU |
| CLIM | Hourly climatology (stamped product, `sonde_v2/hourly.py`, design B) | 1 | CPU |
| GBM-Q19, GBM-Q, GBM-LS | GBM-hourly (round-3 §4.1) | 3 | A1, A2 |
| LSTM-128, LSTM-256 | LSTM-hourly (§4.2) | 2 | A3 |
| RNH-CMAL128, RNH-Q256 | R-NH-hourly (§4.3) | 2 | A4 |
| MF-D, MF-2× | MF-LSTM-NWP, Hy2DL `MF2LSTM` (§4.4) | 2 | A5 |
| TFT-P1, TFT-P2 | Padrón TFT, temperature only (lead rulings S1, 02) | 2 | A6 |
| C2-U, C2-M, C2-C | Chronos-2 ZS uni, multi, cov (§4.5) | 3 | existing files |
| TF3-U, TF3-C | TimesFM-3.0 ZS uni; cov with the §4.5 covariates as past-and-future covariates (§8) | 2 | A7 |
| EW-2 | Equal-weight Vincentized average of GBM-Q19 and C2-C (the diagnosed pair) | 1 | CPU |
| EW-ALL | Equal-weight Vincentized average of every REF-STACK member | 1 | CPU |
| REF-STACK | The §5 cross-fitted stack of every baseline configuration (E2-H-B analogue) | 1 | CPU |

**Count.** That is 22 references for temperature and 20 for SC and DO (TFT is temperature only).

**Learned references** keep the stamped parity rules (round-3 §2.8): the same rows, inputs, targets and tuning budget.

**SONDE-HX** is not a reference. It is the round-3 candidate and is reported as such.

---

## 7. Gates (B4, B5; amends plan §5)

**Common definitions:**
- Skill of candidate c against reference r = 1 − CRPS_c / CRPS_r.
- The site statistic is the **median over sites of per-site mean skill**, on the common rows of §5, for sites with
  ≥ 30 scored rows at that lead.
- **The gate statistic is min over r ∈ R_v of median_site_skill(c, r)**, with R_v the §6 list for variable v, written out
  in the G-0 scorer and the freeze record.

### G-0 (development, folds 2 + 3 pooled, run once)

**Pass rule.** A candidate passes for variable v only if the gate statistic is **≥ +0.02 at every lead** (6, 12, 24, 48,
72 h), and its pooled row-weighted skill against every reference is > 0 at every lead.

**Also reported, not gating:**
- HUC4 cluster-bootstrap 95 % CIs (B = 2,000, seed 20261215) for every candidate × reference × lead;
- each fold separately.

**Viability, S-3 carried over.** No freeze for v unless the folds-2+3 95 % CI against the worst-case reference excludes 0
at ≥ 4 of 5 leads.

**Candidate per variable, fixed now:**
- R4-S if it passes G-0 for v;
- otherwise R4-B if it passes;
- otherwise none, and v is reported as negative.

Variables with no candidate leave the confirmatory family before the freeze.

**Registration.** Every G-0 outcome (each candidate × variable × lead × reference, pass or fail) is registered by the G-0
run under experiment `sonde_r4/g0` and reported, wins and losses alike.

### G-1 (confirmatory, the §2 block, one look)

The round-3 §2.3 rule applies unchanged:
- **Bound:** at every lead, the lower 95 % HUC4 cluster-bootstrap bound of the median per-site skill is > 0 against
  **each** reference in R_v.
- **Seeds (C1, lead ruling).**
  - **The candidate has 3 seeds:** R4-B's final refits s = 1, 2, 3. For R4-S, seed s is the stack with R4-B seed s and
    each learned member's seed s.
  - **Every learned reference has 3 final seeds**, inherited from round-3 §6: GBM Q19, Q (from Q19 seed t) and LS;
    LSTM-hourly; R-NH; MF-LSTM; Padrón TFT. REF-STACK, EW-ALL and EW-2 seed t are built from their members' seed t.
    Persistence, climatology and the zero-shot TSFMs are deterministic, with one fit.
  - **Every-seed rule:** the bound above holds for every candidate seed s against every seed t of every reference (9
    pairs for a learned reference, 3 for a deterministic one).
  - **Per-reference 3-seed mean skill:** for each reference, the mean over s of median_site_skill(c_s, r_s) (matched
    index; r_s = r for a deterministic reference). It is reported with its bootstrap CI and must have a point estimate
    > 0 at every lead. It is the diagonal s = t, three of the nine pairs, and it is not the gate: the every-seed rule
    above is.
  - **Holm p:** the maximum over leads × seed pairs × references of the one-sided bootstrap p.
  - **At G-0** every model has one fit per fold, with no seeds.
- **Pooled estimate:** the pooled row-weighted point estimate is > 0 at every lead.
- **Bootstrap:** B = 10,000, seed 20261207.
- **Holm** over the confirmatory variables (m ≤ 3), with the intersection–union p.

**The look.** References are frozen as final fits on all 1,803 pool sites. REF-STACK and R4-S weights are frozen from
all three folds' OOF rows. The freeze record lists R_v, the weights, the seeds and every sha.

**S-2 (novelty) carried over.** If R4-S's G-1 margin over REF-STACK is within 0.002 at the mean over leads, there is no
SOTA label. The lead decides in writing whether the look proceeds.

**The bar is not lowered:**
- +0.02 is above δ\* = 0.015;
- the reference set is the stamped set plus TimesFM-3.0, two equal-weight averages and REF-STACK;
- every configuration counts separately in the minimum.

**Expectation, stated before any result.** On the fold-1 numbers, beating REF-STACK by +0.02 at 24–72 h is unlikely. A
G-0 failure is the most probable outcome, and it will be reported as such.

---

## 8. Literature and foundation-model references (B6)

### 8.1 Zenodo 10.5281/zenodo.24892361 (Raszka, Grycz, Pati; v1, 2026-12-06)

**Read:** `results/table_main.csv`, `friedman.json`, `contamination.csv` and the README, all from the record's archive.
The article is submitted to *Environmental Modelling & Software* and not yet available.

**Task:** 1–72 h DO, temperature, SC and pH at 66 USGS sites, WY2018–2025. The covariates are NASA POWER meteorology
(past only), with **no NWP**. Methods give 9 deciles, and the metrics are relative to seasonal naive.

**Main table** (relative CRPS, lower is better; relative MAE by lead block):

| Method | rCRPS | rMAE 1–6 h | rMAE 7–24 h | rMAE 25–72 h |
|---|---|---|---|---|
| LSTM | 0.614 | 0.391 | 0.744 | 0.795 |
| BiGRU-Att | 0.616 | 0.396 | 0.747 | 0.797 |
| TimesFM 3.0 + cov | 0.640 | 0.319 | 0.727 | 0.839 |
| Chronos-2 + cov | 0.650 | 0.333 | 0.741 | 0.852 |
| TiRex-2 + cov | 0.660 | 0.342 | 0.778 | 0.856 |
| TiRex-2 | 0.662 | 0.344 | 0.781 | 0.859 |
| Chronos-2 | 0.677 | 0.355 | 0.786 | 0.882 |
| N-HiTS | 0.677 | 0.432 | 0.827 | 0.869 |
| TimesFM 3.0 | 0.681 | 0.342 | 0.787 | 0.888 |
| LightGBM | 0.691 | 0.509 | 0.880 | 0.867 |
| TimesFM 2.5 | 0.692 | 0.361 | 0.819 | 0.901 |
| Moirai 2.0 | 0.702 | 0.382 | 0.833 | 0.906 |

**Reading for us:**
- trained LSTMs lead overall;
- covariate TSFMs lead at 1–24 h, with TimesFM-3.0 + cov ahead of Chronos-2 + cov;
- their LightGBM is a single untuned CPU configuration without NWP.

**Consequences:**
1. The LSTM references (LSTM-hourly, R-NH, MF-LSTM) are run, not just listed (§6).
2. **TimesFM-3.0 joins as a reference at every lead,** uni and cov.
   - Weights: `google/timesfm-3.0-pytorch` (open weights). They are pinned by Hugging Face revision sha at download,
     after `df` checks.
   - Package: `timesfm` 3.0.2 with its `timesfm3` module, already in `sentinel2` (no install).
   - Licence: TimesFM Non-Commercial License v1.0. It permits "testing, evaluation, or research not tied to commercial
     gain". The installed package metadata (`timesfm-3.0.2.dist-info/METADATA`) states that the 3.0 pretrained weights
     are "restricted to non-commercial, non-production use. Commercial or production use … is not permitted".
   - **Consequence:** TimesFM-3.0 is used for research evaluation only. Any R4-S label is research-only and not
     deployable (§4). The licence is disclosed in every report that uses it.
   - **Fidelity:** TF3-C passes the same §4.5 forcing as **past-and-future** covariates (`past_future_covariates`). This
     is the analogue of Chronos-2-cov, stronger than the benchmark's past-only covariates. The context and horizon
     match Chronos.
   - It is the strongest TSFM in the benchmark at 1–24 h.
3. **Not added (recorded):**
   - **TimesFM-2.5** (installed, Apache-2.0): dominated by TimesFM-3.0 at every lead block in the benchmark.
   - **TiRex-2** (Apache-2.0): behind TimesFM-3.0 + cov and Chronos-2 + cov in every lead block. Its covariates are past
     only, so it cannot use NWP. It is not installed, and installing it means a new environment (a lead decision,
     RQ4-3).
   - **Moirai 2.0:** the weakest TSFM in the table, and `uni2ts` is not installed.

### 8.2 Pretraining corpora (contamination disclosure)

**Chronos-2** (arXiv:2510.15821, data section and Table 6, read 2026-12-15):
- 26 real univariate datasets: energy, transport, USHCN, Weatherbench, Temperature-Rain, cloud traces, KDD Cup 2018, M4
  and Wiki;
- multivariate and covariate tasks are trained on synthetic data only;
- no USGS, hydrology, river or water-quality data is listed, and no cutoff date is given.

**TimesFM-3.0** (model card):
- GiftEvalPretrain excluding fev-bench overlaps, Wikipedia pageviews (to Nov 2023), Google Trends (to the end of 2022),
  and synthetic data.
- The GiftEvalPretrain dataset listing (Hugging Face, by dataset name) has no USGS, river, stream or water-quality
  dataset. Its nearest relatives are weather, ERA5, CMIP6 and air quality.

**Not verified at the series level.** The S-T sensitivity, and WY2026 later, remain the guard.

### 8.3 Other sources

The plan's §3, as re-verified by M1 on 2026-12-15, stands, with these corrections:
- Padrón TFT 0.70 °C is from the article page; the final paper's table is to be quoted in reports;
- the Zenodo statement is corrected as in §8.1.

---

## 9. Compute (B7; replaces plan §6)

**Cap.** The round-4 cap is **460 GPU-h** (lead, C1), stop-and-ask, counted as card-hold time. M1 reports at 25 %, 50 %
and 75 % of the projection, and before any projection passes 460.

**GBM forecasting is CPU only.**
- E1 adds a forecast-only path. It loads boosters by their stored keys, checks a per-configuration store sha (entry-24
  review note 2) and never rebuilds the fit or ES matrices.
- It holds no GPU lock.
- Chunks are ≤ 2 h, and a segment that writes no chunk stops and reports (the zero-progress stop).
- **Entry 24 is superseded for round 4 by E1.** It is not used.

**Stage 1, to G-0** (folds 1–3 unless noted):

| Line | Item | GPU-h, point (range) | Basis |
|---|---|---|---|
| A1 | GBM Q19 fits: fold 2 (258 boosters left), fold 3 (285) | 33 (25–50) | fold 1: 24.9 including about 10 of load and forecast hold |
| A2 | GBM LS: 2 boosters × 15 units × 3 folds; Q reuses Q19 | 6 (4–12) | per-booster cost of A1 |
| A3 | LSTM-hourly × 2 configurations | 11 (7–25) | amendment 7 × cost-smoke ratio × S5-2 saving |
| A4 | R-NH × 2 | 18 (11–35) | same, from 11 |
| A5 | MF-LSTM × 2 | 10 (6–22) | same, from 6 |
| A6 | Padrón TFT × 2, temperature | 24 (12–48) | route estimate 12. Round-3 rulings 02's report trigger (2 × route estimate = 24) equals this point estimate, so it is replaced: **stop-and-ask** when the projection passes the lower of 48 and the headroom |
| A7 | TimesFM-3.0 ZS uni and cov, 3 targets, 1,803 sites | 30 (15–90) | Chronos-2 uni and cov about 28 of 34.5; larger model. A cost smoke comes first; **stop-and-ask** when the projection passes the lower of 45 and the headroom |
| A8 | R4-B, 3 folds | 54 (40–75) | about A1 per fold |
| A9 | Cost smokes, byte checks, GPU tests | 4 | |
| | **Stage 1** | **≈ 190 (124–361)** | |

**CPU work in Stage 1:**
- GBM forecasts: Q19, Q, LS and R4-B, about 4–5 CPU-h per fold and configuration;
- persistence and climatology;
- equal-weight averages, stacks and G-0 scoring, all at nice 10 with 4 threads.

**Stage 2: G-1, only for a variable that passes G-0** (finals on all 1,803 pool sites):

| Line | Item | GPU-h |
|---|---|---|
| B1 | R4-B, 3 final seeds | 75 |
| B2 | GBM Q19 + LS finals, 3 seeds each (C1) | 90 |
| B3 | Learned-reference finals (LSTM, R-NH, MF, TFT), 3 seeds per configuration (C1) | 66 |
| B4 | Chronos-2 (3 modes) and TimesFM-3.0 (2) zero-shot on the new-site block | 26 |
| B5 | Look | 4 |
| | **Stage 2** | **≈ 261** |

**Total point estimate: ≈ 451 GPU-h**, against the 460 cap.
- The ranges pass it: round 3's Chronos line overran its plan about 6×.
- Stage 2 runs only for a variable that passes G-0.
- **Rule:** before Stage 2, M1 re-projects from measured Stage-1 costs. If the projection exceeds the remaining cap, M1
  stops and asks the lead before any Stage-2 fit.
- **Headroom** (for the A6 and A7 guards) = 460 − GPU-h spent − the point estimates of every unfinished line of both
  stages, recomputed when the line's projection is updated. The line guards are primary. The rule above ("before any
  projection passes 460") is the backstop.
- **R4-C** (about 40 GPU-h) is outside both stages. Its lead OK is a **cap decision**: the authorisation states the
  then-current projection and headroom, and either raises the cap or names what is cut. About 40 does not fit in the
  9 of headroom at the current point estimate.

**GPUs and limits:**
- the lock helper with `--min-free-mb`, never GPU 2, never a card with another user's process;
- segments ≤ 2 h with exit-75 resume;
- disk floors 65 GB on `/` and 100 GB on `/shared/data03`.

---

## 10. Code entries and order of work

**Each entry:** P3-1 pin through `scripts/data/sonde_r4_codepin.py`, then independent review, then the lead's stamp.
None runs on folds 2/3 before its stamp.

| Step | Entry | Content |
|---|---|---|
| 0 | (RQ4-1) | The exact-G counts script and its counts row (§2). It comes before any round-4 fit. |
| 1 | **E1** | Forecast-only CPU GBM path; per-configuration store sha; zero-progress stop; a byte-identity check at production scale against fold 1's single-pass OOF file (entry-24 review note 3); the diagnosis ≥ 30-row rule with the S-1 parity test. Supersedes entry 24 for round 4. |
| 2 | — | Fold-2/3 GBM Q19 completion and LS fits (GPU), forecasts (CPU). Learned references on folds 1–3 through the stamped round-3 code (entries 20–23). |
| 3 | **E2** | The TimesFM-3.0 wrapper (uni and cov, 19-level conversion as for TimesFM-2.5), with weights pinned. Then its runs. |
| 4 | **E3** | R4-B (features, residual target), then its fits on folds 1–3. |
| 5 | **E4** | `sonde_r4/stack.py` v2 (§5 solver, cross-fit), the equal-weight references and the G-0 scorer (§7). Mutation tests in scratch copies only. |
| 6 | — | The G-0 run, once, registered. |
| 7 | — | The report to the lead, then Stage 2 or close. Before G-1, the M1-H3 + M1-N look route is defined in `newsite_guard` (`FREEZES`, `LOOK_DIRS`), pinned, reviewed and stamped. |

**Fold-1 development scores** of the new references and of R4-B, if any are computed before G-0, are registered
as development rows and disclosed. They are never G-0 inputs.

**Reserved sites:**
- every round-4 loader calls `reserved.assert_no_reserved` on the sites it loads; this is already in the three pinned
  scripts;
- E1–E4 add it to each new loader, with a test that a reserved ID is refused;
- no loader reads the Zenodo archive or the shared old hourly tier's 41 non-split files.

---

## 11. Rules kept

The following continue as in round 3:
- no `python -c` or stdin;
- every run inside `TrainingRun`;
- no hand edits to the registry, FREEZE files, locks, rulings, stamped files or 0444 files;
- `sentinel2` with `-B`, and no installs;
- 4-thread environment variables;
- pytest at nice 15, one at a time;
- CPU jobs at nice 10 and only below load 60;
- no commits;
- at most 2 helpers;
- slips logged in `runlog/review_events.log`.

---

## 12. Rulings requested at the stamp

- **RQ4-1:** counts-only access to the locked new-site tiers for the exact-G row: the `time_utc` index, `<var>_n` and
  `_prov` columns only, through a guard function the lead approves (§2).
- **RQ4-2:** accept the configuration cap of 5 and the candidate order R4-S → R4-B (§4, §7).
- **RQ4-3:** confirm that TiRex-2 and Moirai 2.0 are not added (§8.1), or approve a separate environment for TiRex-2.
- **RQ4-4:** accept the two-stage budget with a re-projection before Stage 2 (§9).

**The lead's intended rulings (2026-12-15, subject to the stamp):**
- RQ4-1 approved in principle, implemented exactly to §2's refusal list;
- RQ4-2 accepted (cap 5, R4-S then R4-B);
- RQ4-3: TiRex-2 and Moirai 2.0 stay out, with no separate environment;
- RQ4-4 accepted, with R4-C decided only after G-0;
- C1: 3 final seeds for every learned reference, and the cap raised to 460 GPU-h.

## 13. Deviations log

- **Revision 3 (2026-12-15), before any stamp,** answering the reviewer's conditions C1–C4 and the lead's rulings:
  - C1: reference final seeds kept; the gate's seed use stated; Stage 2 at 261 and the cap at 460;
  - C2: the guard specification written into §2;
  - C3: the TimesFM-3.0 non-production restriction quoted and its consequence stated; the licence dropped from the
    Moirai reason;
  - C4: the two Zenodo remnants deleted (incident log I-1);
  - non-blocking: the `398003051097` description, the Stage-1 low of 124, the fold-1 development-score rule and the
    look route.
- Pin v2 (`e7d33a558c59`) is superseded by v3. Nothing ran between them.
- **Revision 4 (2026-12-15), before any stamp,** making the lead's ruling on the revision-3 review (row
  `eaefea6b5d53`):
  - M-1: A7's guard tied to the headroom;
  - M-2: A6's flag replaced by a stop-and-ask;
  - M-3: R4-C's OK bound to a cap decision;
  - M-4: refusal 7's open-claim definition restored. The list has eight numbered refusals; the aggregates-only
    paragraph after it is not a ninth;
  - M-5: the supersession recorded for refusal 5;
  - M-6: the 3-seed mean marked as the diagonal and not the gate.
  It also carries the lead's ruling on the counts-guard spec defects F1–F4 (row `13a381d9c627`, erratum
  `ed19854a69e4`), found by building the guard in scratch before the stamp:
  - F1: the `os.stat` snapshot accepted as refusal 8's check, disclosed as not a content hash, with the vacuity trap
    closed by refusing a zero or differing file count;
  - F2: the footer wording accepted verbatim;
  - F3: the allow-list wording accepted, with the missing-field catch narrowed;
  - F4: G fixed as HUC4 units with ≥ 30 scorable +72 h rows, before any count was computed.
  The erratum also corrects which directories carry mode 0300 (the `sites/` subdirectories, not the tiers).
  Nothing else changed.
