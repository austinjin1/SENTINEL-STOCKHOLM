# D7 TroutRefuge — pre-registration protocol (coldwater fish occupancy at unsampled reaches)

**Status:** v1.0, written 2026-11-09 **before any D7 code, split or model** (RESEARCH_PLAN §8 D7, §14, §15; lead
direction 2026-11-09). Validation only until a FREEZE record; **test-look write-ups go only to
`downstream_troutrefuge_test_results.md`** — this file is never edited after its FREEZE.
**Code (to be written after this protocol):** `sentinel/models/downstream/troutrefuge.py`,
`sentinel/models/downstream/troutrefuge_guard.py` (D7-only hardened single-look guard),
`scripts/train/downstream_troutrefuge*.py`, `scripts/data/build_troutrefuge_streamtemp.py`.
**Data:** `nars_streams` (NRSA fish counts + NRSA fish autecology `src_temp_nrsa`; public domain), `downstream_catchment`
(StreamCat + COMID links of NRSA sites), new `troutrefuge_streamtemp` (EPA StreamCat modelled stream temperature
MAST/MSST/MWST 2008/2009/2013/2014 for the same COMIDs; public domain), `forcings_daily` (gridMET), `sonde_daily`
(E7 overlay only). **Observed / external covariates only — no SENTINEL upstream output** (cross-fitting rule not
triggered; `crossfit.phase1_no_upstream` applied).

## 1. Question, labels, claim target
Predict **coldwater fish occupancy** at stream reaches without a fish survey: label = 1 if an NRSA fish sample
(first visit; sample types of the NRSA fish protocol) contains ≥ 1 taxon whose NRSA autecology temperature class
is **coldwater (`CD`)** (trait table of the visit's own survey cycle; taxa without a class are ignored); 0 if the
visit's fish sample contains only cool/warm/unclassified taxa. Visits without any collected fish are not in the
NRSA fish-count table and are excluded (disclosed: zero-catch reaches are not labelled).
Secondary label: salmonid (family SALMONIDAE) presence.

## 2. Split (frozen with `--freeze-split` before any fit)
Survey roles as D5 (independent task, separate split file): **train = NRSA 2008-09 + 2013-14, validation =
2018-19, test = 2023-24** (no D7 label of 2023-24 has been read by any workstream; D5's test look scored benthic
condition only). Location clusters = the frozen 1-km `visit_location` map of D5 (reused read-only). Primary
evaluation = **new locations** (cluster with no first visit in any fitting cycle); all first visits secondary.
Test-time fit = train + val cycles (as D5). Bootstrap unit HUC4 (HUC8 secondary).

## 3. Comparators (fixed before any fit; same configuration budget per learned family)
- Simple: prevalence; ecoregion rate; location kNN (15 nearest training reaches in other clusters); logistic on
  geography (lat, lon, elevation, ecoregion).
- **Thermal-threshold incumbent (published model output):** score = −MAST, EPA StreamCat modelled mean August stream
  temperature (Hill et al. 2013, *Freshwater Science* 32:39–55, RF on 2008–2014 temperature records), year matched
  to the visit (2008 → 0809, 2013 → 1314, 2014 → later cycles; disclosed); also reported as the binary rule
  MAST ≤ 20 °C (EPA 910-B-03-002 salmonid criterion).
- **RF occupancy incumbent:** random forest (500 trees, sqrt mtry; Hill-2017-style, as D5) on StreamCat + MAST/MSST/MWST.
- Feature-matched RF on the challenger's features (parity).
- Challengers: LightGBM (3 seeds) and L2 logistic on geography + StreamCat + MAST/MSST/MWST + gridMET summer climate
  of the 3 calendar years before the visit (observed, ends before the visit).
- **Configuration cap: ≤ 40** configurations for D7 in total (all families, all iterations; 8 per learned family in
  phase 1, inner leave-one-ecoregion-out CV on the training cycles, criterion AUROC).

## 4. Endpoints and claim rule (§15.1)
Primary: **AUROC, validation new locations** (claim on test new locations). Paired HUC4 cluster bootstrap. A claim
requires the frozen challenger to beat the RF occupancy incumbent, the thermal-threshold incumbent, the
feature-matched RF and the strongest simple baseline, all with CI > 0, Holm over these four, **and** a per-seed paired
point estimate > 0 for each of 3 seeds. Otherwise "competitive"/"negative". Power check before any fit; a (model,
event) cell with < 30 positives or < 10 HUC4 clusters with positives is **underpowered** (events power rule).

## 5. Harmful-event angle — E7 thermal stress (secondary, exploratory)
Shared `sentinel/eval/events.py` v1.0 (imported, never copied): **E7 = 7DADMax > 20 °C** at **coldwater-eligible**
sonde sites (`events.coldwater_eligible`, train-block rule; series `temp_c_max` → `temp_c_7dadm` via
`events.derive_series`, state via `events.event_state`). Overlay: NRSA fish sites within 5 km (same HUC8) of a
coldwater-eligible USGS sonde site with ≥ 30 observed Jul–Aug days in the visit year: report the association between
the D7 occupancy probability and the observed E7 state-days of that summer (`events.state_metrics`, with the
occupancy probability as the score of "no E7"). Power-flagged; no claim. M6 owns the E7 forecasting track; D7 does
not duplicate it.

## 6. Single-look guard (lead hardening, 2026-11-09)
D7-only module `troutrefuge_guard.py` (the shared downstream `testlook.py` is FREEZE-hashed and is not edited):
pinned data + environment + every frozen artifact verified **before** the claim; claim = O_EXCL marker **and** a
`look_claimed` registry row, refused if any registry row of the look's experiment exists; protected rows loadable only
while an unscored claim of this freeze is open; predictions written once and **sealed** (0444 + `SHA256SUMS`, O_EXCL
marker) before any registry write; **access closed at sealing**; `--rescore-from-saved` scores only the sealed,
sha-checked predictions, and is refused after `SCORED.json`; any exception (`BaseException`, incl. interrupts) before
sealing writes `ABORTED.json` + a registry row (claim closed); the FREEZE records the **full import-closure hash**
(sha256 of every `sentinel/` module imported by the test path, computed at freeze time and re-checked before the claim).

## 7. Iteration, freezing
Validation only; one change at a time; every configuration logged; cap §3. No git (user instruction): ordering
evidence = registry timestamps + prereg snapshot + tar.gz archive of hashed files at freeze.

## 8. Frozen split, counts and power (filled from `--freeze-split` / `--build-only`, before any fit)
- **Amendment (2026-11-09, before any D7 code ran beyond a refused data request):** the project StreamCat client
  excludes MAST/MSST/MWST on purpose (modelled stream temperature overlaps SENTINEL temperature targets;
  `docs/datasheets/streamcat.md`). Therefore: (i) **no D7 challenger or RF incumbent uses MAST/MSST/MWST**; feature
  sets are geography + curated StreamCat (incl. PRISM 1991–2020 tmax/tmean normals) + gridMET summer climate;
  (ii) the **thermal-threshold incumbent** is MAST (Hill et al. 2013) **only if the lead approves using the excluded
  metric as a comparator score** (never a feature); otherwise (default) it is an observed-input thermal rule:
  predicted August stream temperature from a linear air–water regression on the PRISM tmax normal of the watershed
  (Mohseni-type, fitted on training reaches with NRSA field water temperature measured in Jul–Aug), score =
  −prediction, plus the binary rule ≤ 20 °C. The new data source `troutrefuge_streamtemp` is withdrawn unless approved.
- **Trait harmonisation (2026-11-09, before labelling):** NRSA fish temperature classes (`src_temp_nrsa`) exist only
  in the 2013-14 and 2023-24 fish-taxa tables. Class per taxon = by upper-case taxon name, **2013-14 first, then
  2023-24** (taxonomic metadata, not labels); `CD` = coldwater; hybrids/uncertain codes (`CL?`, `WM X CL`) are not
  coldwater. Taxa unmatched in both tables are unclassified. The share of fish individuals with a class is reported
  per cycle.
- **Split frozen 2026-11-09:** `downstream_troutrefuge_split.json`, **sha256 `587caeca6c634e944d8268b001becbcca8ba650d3244f68f4c2bdad3e6f84a3c`**
  (visit roles by survey; D5 1-km location clusters, else own site id). Disclosure: building the unit table reads
  all cycles' fish counts into memory (as D5's `load_units`); test-cycle labels are not stored in the split, are
  dropped (`common.drop_protected`) before any count, and no test-cycle number was printed.
- **Counts / power (`--build-only`, train + val only, no fit):**
  | set | n | coldwater-occupied (y_cold) | prevalence | HUC4 with positives | paired MDE | salmonid positives |
  |---|---|---|---|---|---|---|
  | train (0809 + 1314) | 3,813 | 910 | 0.239 | 114 | 0.023 | 841 |
  | val all (1819) | 1,594 | 379 | 0.238 | 89 | 0.036 | 359 |
  | **val new locations** | 806 | 201 | 0.249 | 70 | 0.050 | 188 |
  Median share of classified fish per visit 1.0. Not underpowered (≥ 30 positives, ≥ 10 HUC4).
- **Lead decision (2026-11-09, recorded before the fetch):** MAST (Hill et al. 2013) is approved **as a comparator
  score only** (the published thermal incumbent; any overlap of its training data with our test favours the
  incumbent → conservative). Conditions: dedicated fetch `scripts/data/fetch_mast_d7.py` into its own dataset
  `d7_mast` (manifest, datasheet, content pin in the D7 data pins); the shared StreamCat client is not modified;
  MAST/MSST/MWST can never enter any D7 challenger feature matrix (enforced in code, unit-tested); no other
  workstream may read `d7_mast`. **Both thermal incumbents are kept** — MAST rule (score −MAST, plus binary
  MAST ≤ 20 °C) and the observed air–water rule — and the claim must beat both (Holm family grows to five:
  RF occupancy incumbent, MAST thermal incumbent, air–water thermal incumbent, feature-matched RF, strongest simple).
- **Phase-1 budget and comparator details (pre-registered 2026-11-10, before any D7 fit):** learned families tuned by
  inner leave-one-ecoregion-out CV on the training cycles (criterion AUROC), 8 configurations each: RF occupancy
  incumbent (StreamCat only; max_features × min_samples_leaf grid), feature-matched RF (challenger features), LightGBM
  challenger (num_leaves × min_child × colsample grid; 3 seeds averaged), L2 logistic challenger (8 C values); the
  air–water rule is one fitted configuration → 33 of the 40-configuration cap. Air–water rule (thermal incumbent 2):
  ordinary least squares of NRSA field water temperature on the watershed PRISM 1991–2020 tmax normal (`tmax9120ws`),
  fitted on training-cycle first visits sampled 1 Jul – 31 Aug; score = −prediction; binary rule prediction ≤ 20 °C.
  Challenger features: lat, lon, elevation, ecoregion one-hot, curated StreamCat (incl. PRISM normals), gridMET mean
  June–August Tmax and precipitation of the three calendar years before the visit (nearest cell ≤ 30 km); visit
  day-of-year is **not** a feature for occupancy (it is a sampling-design variable).
- **Numeric track (user requirement 2026-11-10; secondary, descriptive, no claim):** target = **NRSA field water
  temperature (°C) at first visits sampled 1 Jul – 31 Aug** (instantaneous measurement; noisy). Model: quantile
  LightGBM (q 0.05 / 0.5 / 0.95; fixed num_leaves 15, min_child 20, lr 0.03, 400 trees) on the challenger features plus
  visit day-of-year and gridMET mean Tmax of the 7 days ending the day before the visit. Comparators: MAST (Hill et al.
  2013, year-matched, the published August-mean model — a different target definition, disclosed), the air–water rule,
  the training ecoregion mean. Metrics: RMSE, R², 90 % PI coverage and mean width on validation new locations (HUC4
  bootstrap); scored once at the D7 test look as a secondary descriptive result. 1 configuration.
- **Primary challenger (pre-registered 2026-11-10, before any fit):** the challenger family (LightGBM or L2 logistic)
  with the higher **inner-CV AUROC on the training cycles** is the primary challenger (validation is never used for this
  choice); the other is reported as secondary. Strongest simple baseline = best of {ecoregion rate, location kNN,
  logistic-geo} on validation new locations (prevalence is not a candidate). MAST and air–water comparisons use the rows
  where the comparator is defined (MAST covers ≈ 90 % of units).
- **Phase-1 validation result (2026-11-10; run `downstream/troutrefuge/phase1`, 33 configurations):** primary
  challenger by inner CV = LightGBM (inner LOEO AUROC 0.913 vs logistic 0.909; RF incumbent 0.894, feature-matched RF
  0.903). **Validation new locations (n 806, 201 positives, 172 HUC4):** LightGBM 0.9515 [0.930, 0.969]; RF occupancy
  incumbent 0.9441; feature-matched RF 0.9475; logistic challenger 0.9410; location kNN 0.9006 (strongest simple);
  logistic-geo 0.888; ecoregion rate 0.866; MAST rule 0.883 (n 746); air–water rule 0.850. Paired Δ AUROC of the
  primary challenger: vs RF incumbent **+0.0074 [−0.0027, +0.0188]** (p 0.16, not significant; 3/3 seeds > 0);
  vs feature-matched RF +0.0040 [−0.0056, +0.0148]; vs MAST rule +0.066 [+0.035, +0.099]; vs air–water rule +0.102
  [+0.063, +0.146]; vs location kNN +0.051 [+0.032, +0.075] (last three Holm-rejected). All first visits (n 1,594):
  vs RF incumbent +0.0067 [+0.0004, +0.0133], p 0.038, **not** Holm-rejected. **Reading: beats both pre-registered
  thermal rules and the simple baselines; ties the RF occupancy incumbent (Δ far below the 0.050 paired MDE). Claim
  rule not met on validation → "competitive" as it stands.** Numeric track (Jul–Aug field temperature, val new
  locations, n 434): quantile LightGBM median RMSE 2.96 °C, R² 0.690 [0.606, 0.756]; air–water rule RMSE 4.00, R² 0.427;
  ecoregion mean RMSE 3.99, R² 0.435; MAST RMSE 10.26, R² −2.98 (see correction below); 90 % PI coverage **0.797**
  [0.753, 0.839] (under-covers), mean width 8.69 °C.
- **Comparator correction and amendment (2026-11-10 17:35 UTC — after the phase-1 validation result above, before any
  phase-1b computation, before any test access; the only MSST numbers seen so far are label-free column summaries):**
  (i) **Naming error corrected.** In Hill et al. 2013 / StreamCat, **MAST = mean *annual* stream temperature**, MSST =
  mean *summer* (July–August) and MWST = mean winter stream temperature. §3 and the datasheet called MAST a "mean
  August" temperature — wrong (my error). Consequences seen in phase 1: the binary rule MAST ≤ 20 °C is nearly vacuous
  (validation sensitivity 0.905, specificity 0.007; median MAST 11.8 °C), and MAST is ≈ 10 °C below Jul–Aug field
  temperature (hence R² −2.98). The pre-registered MAST rule is therefore a **weak form** of the published thermal
  incumbent; its ranking score (−MAST) is still a legitimate comparator and stays.
  (ii) **Thermal incumbent 3 added: `msst_rule`** = −MSST (modelled mean summer stream temperature, same year map as
  MAST), plus the binary rule MSST ≤ 20 °C — the form that matches the 20 °C salmonid summer criterion. Same restricted
  dataset `d7_mast` (fetched under the 2026-11-09 decision; comparator score only, never a feature — the guard regex
  already covers `msst`). Scored by `--phase1b`; no learned family is re-tuned (the frozen phase-1 configurations and
  saved validation predictions are reused; the LightGBM challenger is refitted at its selected configuration only to
  obtain per-seed predictions).
  (iii) **Claim rule now requires beating six comparators** (Holm over six): RF occupancy incumbent, MAST rule, MSST
  rule, air–water rule, feature-matched RF, strongest simple; each CI > 0 and 3/3 seeds > 0. This change was made
  after seeing phase-1 validation results; it can only make the claim harder.
  (iv) **Numeric track:** MSST added as the like-for-like published comparator (modelled Jul–Aug mean vs Jul–Aug field
  temperature). The MAST numeric row stays, labelled "annual mean — level not comparable".
  (v) **Prediction-interval calibration (1 configuration):** conformalised quantile regression (Romano, Patterson &
  Candès 2019). Conformity score E = max(lo − y, y − hi) with lo = min(q05, q50), hi = max(q95, q50), from **inner
  leave-one-ecoregion-out out-of-fold** predictions on the training cycles (same fixed quantile-LightGBM settings);
  calibrated interval = [lo − Q, hi + Q], Q = the ⌈(n + 1)·0.9⌉ / n empirical quantile of E. Validation is not used
  to calibrate. Uncalibrated coverage stays reported next to it.
  (vi) **Configuration count:** 33 + 1 (MSST rule) + 1 (CQR) = **35 of 40**.
  (vii) **Lead confirmation requested:** the 2026-11-09 approval names MAST; MSST is used here under the same
  conditions (comparator score only). If the lead declines, the `msst_rule` rows are withdrawn and reported as withdrawn.
- **Phase-1b validation result (2026-11-10; run `downstream/troutrefuge/phase1b`):** LightGBM refit reproduces the saved
  phase-1 predictions exactly (max abs diff 0.0). **MSST rule AUROC 0.9219 [0.896, 0.947]** on validation new locations
  (n 780 with MSST, 198 positives) — far stronger than the MAST rule (0.883) and the air–water rule (0.850); binary
  MSST ≤ 20 °C: sensitivity 0.864, specificity 0.783 (n 1,519). Primary challenger vs MSST rule: **+0.0295
  [+0.0123, +0.0469]**, p < 0.001, 3/3 seeds > 0 (all first visits +0.0487 [+0.034, +0.064]). **Holm over six
  (validation new locations): rejected for MAST, MSST, air–water and location kNN; not rejected for the RF occupancy
  incumbent (p 0.16) or the feature-matched RF (p 0.39).** Reading unchanged: D7 beats every thermal incumbent and
  simple baseline, ties the RF occupancy incumbent → "competitive" on validation; not a "beats incumbent" result.
  Numeric: MSST RMSE 3.23 °C, R² 0.618 (n 419) vs quantile LightGBM 2.96 °C, R² 0.690; paired RMSE difference on MSST
  rows −0.38 °C [−0.54, −0.22] (all first visits −0.54 [−0.66, −0.42]). CQR margin 1.62 °C (n_cal 2,019; OOF
  uncalibrated coverage 0.772): 90 % PI coverage 0.797 → **0.935 [0.905, 0.962]**, mean width 8.69 → 11.94 °C (all first
  visits 0.946 [0.928, 0.962]) — now slightly over-covering (leave-one-ecoregion-out calibration is harder than the
  new-location task). **Count correction:** the configuration log holds **36 of 40** (32 grid + air–water + numeric
  quantile model + MSST rule + CQR); item (vi) above said 35 because it omitted the numeric quantile model.
- **Lead decisions (2026-11-10 14:25 EST = 19:25 UTC; recorded 19:40 UTC, before any further D7 computation):**
  (a) **MSST is approved as an added comparator, score only**, under the same `d7_mast` restrictions as MAST (never a
  feature; shared StreamCat client not modified; no other workstream reads `d7_mast`). This answers item (vii) of the
  17:35 UTC amendment: the `msst_rule` rows stay. (b) **MAST stays**, with the corrected description (mean *annual*
  stream temperature); the "mean August" wording in §3 is superseded by item (i) of that amendment. (c) **The claim
  family is six, Holm-corrected, and the challenger must beat every listed comparator** (RF occupancy incumbent, MAST
  rule, MSST rule, air–water rule, feature-matched RF, strongest simple). (d) **No freeze candidate is built yet.** A
  pre-registered **ecoregion-transfer track** is being designed; both tracks are to be frozen together and looked at
  in one event. Counts-only design note (no model, no score, no test value):
  `docs/preregistration/downstream_troutrefuge_ecoregion_transfer_design.md`. It is a proposal until the lead approves
  it; on approval its design is copied here as a dated amendment before the first transfer fit.
- **Validation ecoregion-transfer event (2026-11-12 08:08–08:24 UTC; the single pre-registered run; VALIDATION only,
  no test-cycle row read; registry `troutrefuge/transfer_val/*`, 30 rows, split `transfer_val_nrsa1819`; results
  `sentinel_runs/downstream/troutrefuge/transfer_val/transfer_val_results.json` sha256 `7817dab5…`, predictions
  `223b10d7…`).** Design `downstream_troutrefuge_ecoregion_transfer_design.md` (`c7404951…`) as overridden by the lead
  rulings of 2026-11-12 (`2ebe5afc…`, registry row `0d6462029288`): primary metric = **within-ecoregion AUROC**
  (pair-weighted mean of the per-block AUROCs), pooled AUROC a no-weight secondary, 97.5 % intervals and Holm at
  alpha = 0.025 (Bonferroni over the two D7 tracks), HUC4 paired bootstrap B = 2,000, family of six. Each of the nine
  `ag_eco9` ecoregions held out in turn: frozen phase-1 configurations re-fitted on training-cycle rows outside the
  block (3,211–3,516 rows), scoring all validation-cycle (2018–19) first visits inside it; nothing tuned, no new
  configuration (log stays **36 of 40**; the nine fold re-fits of each frozen configuration are not configurations,
  which is why `troutrefuge_transfer.airwater_fit_predict` repeats the phase-1 OLS without writing to the
  configuration log). Scored set n 1,594, 379 positives, 187 HUC4 (89 with positives); **events power rule met**;
  within-ecoregion pairs 33,644 of 460,485 pooled (7.3 %), of which NAP, UMW and SAP hold 73 %; only NAP, UMW and XER
  are evaluable blocks by the power rule. Strongest simple = logistic-geo on the primary metric (0.6556 against
  location kNN 0.6087; on the pooled metric the order reverses, 0.798 against 0.704 — disclosed, the primary-metric
  choice is the designated one). **Primary metric, within-ecoregion AUROC:** challenger (LightGBM) **0.7826**
  [0.7231, 0.8351]; MSST rule **0.8019** [0.7422, 0.8518]; logistic challenger 0.7829; feature-matched RF 0.7667;
  RF occupancy incumbent 0.7628; MAST rule 0.7604; air–water rule 0.6800; logistic-geo 0.6556; location kNN 0.6087.
  Paired Δ of the challenger: vs RF incumbent +0.0198 [−0.0091, +0.0509] (p 0.111, 3/3 seeds > 0); vs MAST rule
  +0.0208 [−0.0327, +0.0634]; **vs MSST rule −0.0231 [−0.0782, +0.0276] (0/3 seeds > 0 — the published summer
  temperature score orders reaches inside an unsurveyed ecoregion slightly better than the challenger)**; vs
  feature-matched RF +0.0159 [−0.0131, +0.0477]; vs air–water rule +0.1031 [+0.0496, +0.1587] (Holm-rejected); vs
  logistic-geo +0.1270 [+0.0541, +0.1905] (Holm-rejected). **2 of 6 Holm rejections → the transfer decision rule is
  not met on the primary metric** (and could not be, with one Δ negative). **Secondary, pooled AUROC:** challenger
  0.9169 [0.8898, 0.9400] vs RF incumbent 0.8936, MSST 0.9111, MAST 0.8663, feature-matched RF 0.9042, air–water
  0.7909, logistic-geo 0.7039; Δ vs RF incumbent +0.0233 [+0.0101, +0.0395] and vs MAST +0.0498 [+0.0145, +0.0858]
  (both Holm-rejected), vs MSST +0.0048 [−0.0159, +0.0238], vs feature-matched RF +0.0126 [+0.0003, +0.0283]
  (p 0.014, not Holm-rejected at 2.5 %); 4 of 6 rejections, 3/3 seeds positive everywhere. **Reading: pooled ordering
  improves on the incumbents, within-ecoregion ordering does not — exactly the gap the lead's ruling 1 was written to
  expose. The transfer track is descriptive/negative on its primary metric; no claim is made from any of it.**
  Per-block Δ (challenger − RF incumbent) positive in 6 of 9 blocks (negative in NAP −0.0031, TPL −0.0296, XER
  −0.0056); HUC2-unit sensitivity (18 clusters, no weight) agrees with every primary conclusion. MAST covers 91.2 %
  and MSST 95.3 % of scored rows. Cost: 927.5 s wall (543.7 s the 9 × 7 fits, 243.0 s the bootstraps), 6 threads,
  one CPU slot. Code: `sentinel/models/downstream/troutrefuge_transfer.py`,
  `scripts/train/downstream_troutrefuge.py --transfer-val` (refuses a second run),
  `tests/test_downstream_troutrefuge_transfer.py` (15 tests).
- **Reading of the transfer event, and the two metrics side by side (lead rulings 2026-11-12 03:30 EST; this entry
  08:29 UTC).** Dates first, because they are the point: the design note was written 2026-11-10 19:40 UTC and the lead
  fixed the **primary metric to the within-ecoregion AUROC on 2026-11-12 01:11 EST, when no transfer number of any
  kind existed** (0 registry rows of any transfer experiment); the event ran 2026-11-12 08:08–08:24 UTC. The metric
  was therefore chosen blind, and the choice decided the outcome:

  | comparator | **within-ecoregion AUROC (primary, fixed blind)** | pooled AUROC (secondary, no weight) |
  |---|---|---|
  | RF occupancy incumbent | +0.0198 [−0.0091, +0.0509], p 0.111, **not** rejected | +0.0233 [+0.0101, +0.0395], p 0.000, **rejected** |
  | MAST rule | +0.0208 [−0.0327, +0.0634], p 0.387, not rejected | +0.0498 [+0.0145, +0.0858], p 0.001, rejected |
  | MSST rule | **−0.0231 [−0.0782, +0.0276], 0/3 seeds > 0** | +0.0048 [−0.0159, +0.0238], p 0.570, not rejected |
  | air–water rule | +0.1031 [+0.0496, +0.1587], rejected | +0.1266 [+0.0787, +0.1851], rejected |
  | feature-matched RF | +0.0159 [−0.0131, +0.0477], p 0.213, not rejected | +0.0126 [+0.0003, +0.0283], p 0.014, not rejected at 2.5 % |
  | strongest simple | +0.1270 [+0.0541, +0.1905], rejected (logistic-geo) | +0.2130 [+0.1454, +0.2798], rejected (logistic-geo) |
  | Holm rejections | **2 of 6** | 4 of 6 |

  **Stated plainly: the pooled figure would have supported a claim against the RF occupancy incumbent; the
  within-ecoregion figure does not.** The difference is not a matter of power — it is what the two metrics measure.
  Only 7.3 % of the 460,485 pooled positive–negative pairs lie inside one ecoregion (33,644), exactly as the design
  note predicted, so the pooled number was mostly measuring how the nine separately fitted models order whole
  ecoregions against each other. That is not the question this track asks: a model deployed where no fish survey
  exists is used to rank reaches **inside** that ecoregion.
- **The finding, in the terms it deserves (lead ruling 2026-11-12).** **A published thermal score orders reaches
  inside an unsurveyed ecoregion slightly better than our model**: MSST (Hill et al. 2013 mean summer stream
  temperature) reaches within-ecoregion AUROC 0.8019 [0.7422, 0.8518] against the challenger's 0.7826
  [0.7231, 0.8351], a paired −0.0231 [−0.0782, +0.0276] with **all three seeds negative**. This is not "no
  significant difference"; the point estimate runs against the challenger on the primary metric. The two Holm
  rejections that did land are both against weak baselines — the air–water rule and logistic-on-geography — which is
  close to saying the model is ahead of the things nobody would deploy and does not separate from the things they
  would (RF occupancy incumbent, feature-matched RF, MAST, MSST). The transfer track is **negative on its primary
  metric**; no claim is made from it.
- **Strongest simple baseline — lead confirmation (2026-11-12).** Ruling 1 substitutes the within-ecoregion metric
  throughout the decision rule, so the designated strongest simple baseline is the one that metric picks:
  **logistic-on-geography** (0.6556 against location kNN 0.6087). Under the pooled metric the order reverses
  (location kNN 0.798 against logistic-geo 0.704); both are recorded in `transfer_val_results.json`, and **the
  conclusion is unchanged under either choice** (either way the comparison is Holm-rejected and the three strong
  comparators are not).
- **Deviation (dated 2026-11-12, lead ruling 3 condition): the air–water comparator is fitted by a second
  implementation.** `troutrefuge_transfer.airwater_fit_predict` repeats the OLS of
  `troutrefuge_models.airwater_rule` instead of calling it, because that function appends to `configs_tried.jsonl`
  and the nine fold re-fits are folds, not configurations (ruling 3) — the D7 log must stay at 36 of 40. The guard is
  `tests/test_downstream_troutrefuge_transfer.py::test_airwater_refit_matches_the_phase1_rule_and_writes_no_configuration`,
  which asserts the two fits are numerically identical on the same input and that the transfer version logs nothing.
  **If `troutrefuge_models.airwater_rule` ever changes, the duplicate is re-verified against it or removed**; a second
  implementation of a comparator is a drift risk even while it is identical.
- **Prior knowledge now held, to be disclosed in the freeze candidate and every write-up (lead correction
  2026-11-12).** Both tracks' validation numbers have been seen, in this order: main-track phase 1 (2026-11-10
  ~17:00 UTC) LightGBM 0.9515 against RF incumbent 0.9441 on new locations, Δ +0.0074 [−0.0027, +0.0188], and inner
  leave-one-ecoregion-out 0.9135 against 0.8939; phase 1b (2026-11-10 ~18:00 UTC) MSST rule 0.9219, Δ +0.0295
  [+0.0123, +0.0469]; the transfer event (2026-11-12 08:24 UTC) as tabulated above — **including the fact that its
  pooled metric looked like a win over the incumbent while its primary metric did not**. The design, the primary
  metric and the decision rule of each track were fixed before that track's numbers existed, which is the point of
  the record; the freeze candidate states both the figures and the date each one arrived.
- **Freeze candidate for BOTH tracks (2026-11-12 09:31 UTC; lead instruction 03:30 EST: freeze and look anyway).**
  `docs/preregistration/FREEZE_CANDIDATE_downstream_troutrefuge.json`, generated **last**, after the data pins; its
  sha256 and the import-closure hash are quoted in `docs/handoff/downstream.md` and in the report to the lead, not
  here, because this file is itself inside the closure the candidate hashes.
  One look covers both tracks, scored in one event, **both tracks' predictions sealed in one file before either is
  scored**. Import closure: 30 files; split `587caeca…`
  (as the code expects); data pins over 23 files with `expected {}`, in four declared dataset folders plus
  `raw/gridmet/site_cells.parquet` (each pin's sha256 is in the pins file and in the candidate, not here);
  environment pin `19a9cedf…` (`pip freeze --exclude-editable`);
  configurations **36 of 40**. New code: `sentinel/models/downstream/troutrefuge_guard.py` (the §6 single-look
  guard), `sentinel/models/downstream/troutrefuge_test.py` (both tracks, one seal),
  `scripts/train/downstream_troutrefuge_test.py`; tests `tests/test_downstream_troutrefuge_look.py` (26) and the
  transfer file (17). **Look order, lead ruling 2026-11-12:** marker and claim row **first**, then test rows, then
  seal, then score — for a test look an interrupt must spend the look (the validation transfer event deliberately
  used the opposite order, flushing its registry rows only after computation, because a validation event may be
  retried). The D4 double-abort wart is fixed here: `abort` is idempotent and writes one `ABORTED.json` and one row.
- **Dry runs on validation through the identical scoring path (2026-11-12 08:55–09:30 UTC, two runs of identical
  code).** `predictions.parquet` **byte-identical** (sha256
  `34df9cb10371a4bc4950ab403f58886f16041d26a7ba35b6de46c5b1b1f020f7`, 4,072 rows: 1,594 main + 1,594 transfer +
  884 numeric; all 29 columns identical); of 1,305 result values, **all 426 AUROC values and every other value are
  identical** — the two `results.json` differ only in the wall-clock seconds each records. Forest prediction is
  single-threaded in the test path (`troutrefuge_test.fit_predict_deterministic`), fits unchanged; a unit test
  asserts it agrees with the shared entry point to 1e-12 and repeats bit for bit. The dry run reproduces the frozen
  phase-1 validation numbers exactly (all first visits: challenger 0.9594, RF occupancy incumbent 0.9527, MSST
  0.9111, MAST 0.8663) and the transfer event's numbers exactly (within-ecoregion 0.7826 against MSST 0.8019), which
  is the check that the test path is the same pipeline. Dry-run label `competitive`, both tracks' rules unmet, as
  expected. Comparison: scratchpad `d7_dry_compare.json`.
- **Expected outcome of the look, recorded before it (2026-11-12).** Negative or competitive on both tracks. The look
  is taken anyway, on the pre-registered schedule: spending test looks only where validation looks promising would
  make the reported set of test results a biased sample of the work done, the declined looks invisible, and every
  reported negative would be doing double duty as evidence that negatives are reported (lead, 2026-11-12 03:30 EST).
- **Pre-test review fixes (independent review returned `fix_then_rereview`; lead rulings D7-1 to D7-4, 2026-11-12
  03:30 EST; applied 11:45–12:10 UTC, before any test access; the look is not spent and no FREEZE exists).**
  (D7-1) **The rescore path is gone.** `--rescore-from-saved`, `troutrefuge_guard.rescore_load` and the `rescore`
  mode of `troutrefuge_test.run` are removed; the runner rejects the flag with a non-zero exit, and `run` refuses any
  mode but `test` and `dryrun`. The review found the path already dead (the look folder's post-seal
  `numeric_margin.json` made the guard refuse it as unlisted); neither available repair was taken, because
  allow-listing a post-seal file weakens the one mechanism that makes the look single, and a flag whose purpose is to
  score again from saved predictions is the capability a single-look protocol exists to prevent. **Nothing is written
  to the look folder after the seal** — the CQR margin lives in `results.json` — so the sealed folder holds exactly
  `TEST_LOOK.json`, `PREDICTIONS_SAVED.json`, `predictions.parquet`, `SHA256SUMS`. If a scoring run ever dies between
  the seal and the result, the recovery is a lead ruling naming the spent look, not a flag anyone can pass.
  (D7-2) **The frozen phase-1 record is pinned and verified.** `phase1_results.json` carries the selected
  hyperparameters and the name of the primary challenger, and `run()` reads both; it is now mode **0444**, its sha256
  `d84f67a3595d2871…` is pinned in the data pins (`expected.phase1_results_sha256`, the same value phase 1b recorded),
  and `troutrefuge_guard.verify_frozen_artifacts` checks existence, read-only mode and sha **before the claim marker
  is written** (protocol §6: every frozen artifact verified before the claim). If the FREEZE also records
  `frozen_artifacts.phase1_results_sha256`, the live file is checked against that too.
  (D7-3) **The vocabulary can now say we lost.** `_decide` emits **`negative`** when a comparator is significantly
  better than the challenger on the track's primary metric — its paired 97.5 % interval excluding 0 on the
  comparator's side — and `competitive` only when no comparator is significantly better and the claim rule is unmet.
  That direction is deliberately **not** Holm-corrected: a correction would make a loss harder to declare than a win.
  The app label is `negative` if either track is. This matters here and not in the abstract: this track's validation
  result is a published thermal score ahead of the challenger inside an unsurveyed ecoregion on all three seeds, and
  the old code would have labelled that `competitive`. Also recorded per comparator:
  `comparators_significantly_better` and `comparators_ahead_on_every_seed` (the latter holds `msst_rule` on the
  validation transfer event even though its interval spans 0).
  (D7-4) **The decision rule and the look orchestration are now guarded by tests**, `tests/test_downstream_troutrefuge_decide.py`
  (16), each killing a mutant the review found surviving: the seed rule dropped, the interval rule dropped, the Holm
  rule dropped, the family tested at 5 % instead of 2.5 %, `claim_met` taken from the **pooled** decision (the metric
  the lead rejected on 2026-11-12 at 01:11), a fit on train + val + test, the seal removed, the abort removed, and
  MSST dropped from either comparator family. The observed validation pattern is tested explicitly: it must come out
  `competitive`, not a claim. `tests/` is outside the import closure, so these cost no candidate hash.
  **Thread count pinned (lead note):** `troutrefuge_test.PINNED_THREADS = 6`; `run()` sets it and refuses to continue
  if the environment disagrees. Two 4-thread dry runs were byte-identical to each other but differed from a 6-thread
  run by ≤ 1e-13 in one column — no result moves, and the sealed file should depend on the code and the data, not on
  who launched it.
- **The first authorised look was spent on an abort (2026-11-13 05:38–05:50 UTC), and one re-look is authorised.**
  FREEZE `b5fac9e07f366755…` (row `6054bb550d40`); claim row `e522eacac72d`, abort row `fb05a7371d68`. The run
  failed in `troutrefuge_test.numeric_predictions`: a quantile LightGBM was handed an **empty evaluation frame**
  (`ValueError: Input data must be 2 dimensional and non empty`). It failed **after the test rows were read and
  before the seal**, so nothing was sealed and nothing was scored: the look folder held only `TEST_LOOK.json` and
  `ABORTED.json`, the registry held exactly two D7 test rows (claim, abort), and the abort record carries a reason,
  a pid and a timestamp with no number in it. **The spent look produced no information of any kind about either
  occupancy track.** Re-authorisation: `docs/preregistration/downstream_troutrefuge_relook_ruling_01.md`
  (sha256 `cd491a5ff1c1be285803bd1a34667f4094b7aad60cefee2ea44348b6600dbf95`, 0444, row `82820001ef7e`), which also
  sets the general rule — a spent look may be re-authorised only when it is **demonstrated, not asserted**, that no
  outcome information was produced — and limits D7 to this one re-authorisation.
  **Sentence that travels with every D7 number, in the row and in every write-up:** *the first authorised look of D7
  aborted before the seal on a defect in a secondary descriptive track, produced no result of any kind, and the
  reported result comes from the second look.*
- **Containment, and the authorised counts (2026-11-13 19:11 UTC; before the second look; no candidate regenerated
  yet).** The fix is containment, not a guard on one mask (ruling condition (a)): **no secondary, descriptive track
  may ever abort a primary track.** `troutrefuge_test.PRIMARY_TRACKS = ("main", "transfer")` and
  `SECONDARY_TRACKS = ("numeric",)`; every step of a secondary track runs through `troutrefuge_test.contained`,
  which records a failure in the output and lets the look proceed, and which **refuses outright to be applied to a
  primary track**. `Exception` is contained; `KeyboardInterrupt` and `SystemExit` are not, because an interrupt is
  not a defect in a track and must still stop the look. A primary track that produces no row is an error, as before.
  An empty numeric evaluation (or fitting) set is now a **declared skip** carrying its counts, not an exception, and
  `score_numeric` returns the same skip when no numeric row was sealed. The results file states the policy, the
  numeric track's status and any contained failure.
  **Authorised counts of the numeric mask (counts of protected rows are permitted, values never; the mask is
  `role AND month in (7, 8) AND temp_field_degc present`):**

  | cycle | first visits | with field water temperature | sampled Jul–Aug | mask selects |
  |---|---|---|---|---|
  | train (0809 + 1314) | 3,813 | 3,763 | 2,048 | 2,019 |
  | validation (1819) | 1,594 | 1,585 | 889 | 884 |
  | **test (2324)** | **1,660** | **0** | 899 | **0** |

  **Declared before the second look: the numeric track cannot be scored on the test cycle at all.** The cause is not
  seasonal — 899 test-cycle first visits were sampled in July or August — but that **no NRSA 2023-24 first visit in
  this extract carries a field water temperature**. No choice of month window changes it. The numeric track
  (secondary, descriptive, never in `claim_met` or H-G4) is therefore expected to report `skipped` with these
  counts, and both occupancy tracks are unaffected.
  Tests: `tests/test_downstream_troutrefuge_decide.py` grows to 25 (D7 total 79), adding the containment rule
  (a primary track may not be contained), a contained failure in each of the numeric track's two steps, an
  interrupt that is *not* contained, the declared skip with its counts, a failing primary track that still aborts,
  an empty primary track refused, and the spent-look sentence travelling in the results file.
