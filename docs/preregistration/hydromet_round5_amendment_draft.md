> **SUPERSEDED, 2026-12-18, and NOT TO BE REVIEWED.** This draft proposed a round whose only arm, R5-S, has since
> failed both of its pre-registered configurations against its own control. It was never stamped. The authoritative
> account is **`docs/preregistration/hydromet_round5_closing_record_20261218.md`**, which supersedes this file at the
> lead's instruction. It is kept unaltered below as the record of what was proposed and why.

# SENTINEL-Hydro (M6, code key `hydromet`): round-5 amendment (DRAFT for the lead's review)

**Status: DRAFT, submitted for the lead's review. NOT STAMPED. Nothing in this file is binding and it releases
nothing.** No England (T-E) label is read, loaded, counted or scored under it; the U-1 cell stays locked and unread;
no number below is a result. It is development evidence and a proposal.

**Written** 2026-12-15, from 16:20 EST, by the M6 workstream agent (AI-assisted). Times from `date`.

**Basis:**
- `docs/preregistration/hydromet_round4_closing_record_20261215.md` — round 4 closed under G-S STOP with no claim
  model;
- the stamped round-4 amendment `hydromet_round4_amendment.md` (sha256 `5e49a4c6…b7f`, stamp row `ec89ffbcf235`)
  and lead rulings 01 (`f6183235f81a`) and 02 (`dfe1a5570373`);
- `docs/plans/round4/M6_round4_dev_log.md`, entries R4-D1 to R4-D18;
- round-4 diagnosis record `$RUNS/hydromet/round4/diag/diag_k2.json` (sha256 `1884350b…031a`, 89 rows
  `M6R4/diag_k2`);
- round-5 development record D1 `$RUNS/hydromet/round5/diag/r5_headroom.json` (§2 below; pre-pin);
- `docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208_rev1.md` — no TabPFN in any role, including as a yardstick;
- `docs/plans/sota_campaign.md`: rule 4 (more data first, under parity), rule 5 (diagnose before capacity), rule 6
  (compute caps), rule 7 (single-look hardening).

**Lead ruling 01 of 2026-12-15 (row `3c3be2d39ad5`) is stamped and is incorporated.** It authorises the England
schema read, confirms that one arm is a round, adopts the oracle-versus-honestly-available distinction project-wide,
and imposes two conditions that §3 and §5 below now carry. This draft is revised accordingly; §2.8 reports the
schema read, which has since run.

**What the lead is asked to rule on**, in order of how much depends on it:

1. ~~**The England schema check.**~~ **ANSWERED by ruling 01 and DONE — see §2.8. All 84 columns are present in the
   England extract and the precondition is met,** so R5-S is not withdrawn on this ground.
2. **The arms and their order (§3).** R5-S primary; R5-C secondary; **R5-B withdrawn and R5-A demoted by D2, both
   before any fit** (§2.6). Only one arm is actually being proposed for compute, and the lead should weigh whether
   that is enough to constitute a round. **D3 (§2.7) has since shown R5-S's premise holds on the US side: the wider
   attribute set predicts the site term 12–14 % better than the stamped 40.**
3. **The parity requirement (§4).** The expanded statics go to every static-reading comparator, which is most of the
   compute in §6.
4. **The gate, the bar and the new controls (§5).** In particular criterion 4 — below X-KNN-S and below R5-S-PERM —
   and the rule that a margin under 0.5 % counts as a failure of that criterion.
5. **The compute budget (§6):** ≈ 6 GPU-h and ≈ 25–55 CPU-h for the screen, under the 18 GPU-h threshold.

The code-pin entry, the gate script and the single-look procedure follow the round-4 pattern and are not re-proposed
here.

**Summary of the diagnosis, for a reader who stops at this page.** The round-4 arms cluster because 77–82 % of the
error is a per-site offset plus that site's seasonal cycle, and because what day-to-day error remains is 84–91 %
common-mode across four unrelated model families — a shared *input* limitation, not a shared architecture.
`temp_c_7dadm` is the worse endpoint because it is a strict 7-day mean of the daily maximum: the smoothing removes
the part of the error the models were getting right on average (the anomaly RMSE falls only 1.6 % under seven-fold
averaging) and leaves the site-specific diel-amplitude bias, which rises 13.4 %. An in-sample oracle recombination of
all nine round-4 arms reaches only 0.0993515 against a bar of 0.09894224, so the family is exhausted; removing the
per-site mean error alone would reach 0.057312.

**Round 5 must widen the site description, not the model.** Two candidate mechanisms were specified, bounded and
withdrawn in the course of writing this file, before either was fitted (§2.6): amplitude composition, because every
honestly-available amplitude is worse than what G1c already does, and day-resolved donor anomalies, because the
regional weather signal they carry is already supplied by the gridded forcings. One arm, R5-S, remains.

---

## 0. Where round 4 left M6

Round 4's gate G-S ran once (00:38–00:45 EST, 2026-12-15, script `scripts/eval/hydromet_r4_gate_s.py` under code-pin
v10, row `621824e0451e`) and returned `gs_pass = 0`, decision row `3aba5953df3f`. Every value below is re-read from
`results/registry.jsonl` for this file, at full stored precision:

| Model | Row | Pooled LORO-dev J_T, seed 0, K2 cells |
|---|---|---|
| X-EW (G1c + Pc-Q, equal weight) | `5d40cf138fe5` | 0.10096147151395624 |
| X-STACK (cross-fitted) | `a0033b523a10` | 0.10199455614789468 |
| **R4-A nested** | `7fc4f72e10f4` | **0.10273779855490467** |
| A1 (donor series as features) | `a12f2ddeb06f` | 0.10273779855490467 |
| X-KNN (donor observed climatology) | `89e24968bd4a` | 0.10282337813362369 |
| G1c | `9bb8a2f8de41` | 0.10319632896706238 |
| G1c-Ta | `d00be66cb655` | 0.1055762589951068 |
| G2c | `28ec67133711` | 0.10803032466597587 |
| A2 (residual form) | `8d0c2b9599d7` | 0.1106191861391948 |
| Pc-Q | `690073d25c10` | 0.11311374289386847 |
| Pc | `1c15d507d34b` | 0.11392928119065218 |

Two facts in that table set round 5's problem.

1. **R4-A nested and A1 are equal to all 17 stored significant figures.** The nested selector chose A1 in all six
   folds, so it added nothing.
2. **The five best models span 0.00223485745310614 in J_T — 2.21 % of the best.** Within that band sit a
   physics-informed boosted tree (A1), a plain tuned boosted tree (G1c), and the same boosted tree fed a donor
   *observed climatology* instead of donor physics (X-KNN, 0.10282337813362369): A1 and X-KNN differ by 0.083 %, and
   A1, X-KNN and G1c lie within 0.45 % of each other. R4-A missed the bar 0.09894224 by 0.00379556, that is 3.84 %
   relative.

**Correction, 2026-12-15 (see §2.10).** An earlier revision of this file described X-KNN as "a lookup table with no
fitted model". **That was wrong.** X-KNN is a fitted LightGBM arm: the frozen G1c recipe with the nested donor
observed monthly climatology appended as input channels (`scripts/train/hydromet_r4_pigbm.py --arm x_knn`, 92
columns, about 3.0 CPU-hours per fold). The correct statement is that **feeding a GBM a donor climatology is as good
as feeding it donor physics** — which is still a statement about information rather than architecture, but a weaker
one than the claim it replaces, and §1.4 is revised accordingly.

---

## 1. Why every arm clusters, and why 7-DADMax is the worse endpoint

All numbers in §1.1–§1.3 are re-read from the round-4 diagnosis record `diag_k2.json` (sha256 `1884350b…031a`),
which reproduces all nine registered K2 J_T values to 1e-9, and from `results/registry.jsonl`. They are development
evidence on a re-used cell and estimate no generalisation.

### 1.1 The error is a bias, not a variance, and flexibility does not remove a bias

`diag.decompose` splits each arm's pooled MSE exactly into three orthogonal parts: the per-site mean error (site
offset), the per-site per-calendar-month mean error after that offset (seasonal), and the rest (day-to-day anomaly).
For G1c:

| Endpoint | site | seasonal | anomaly | site + seasonal |
|---|---|---|---|---|
| `temp_c_mean` | 0.4270793859240141 | 0.341447695199797 | 0.2314729188761886 | **0.768** |
| `temp_c_7dadm` | 0.4598688114620047 | 0.35234556269115513 | 0.18778562584684028 | **0.812** |

Every other arm sits in the same place: the site-plus-seasonal share is 0.769–0.822 across the nine K2 arms and both
endpoints. **Between 77 % and 82 % of the squared error is a per-site constant plus that site's seasonal cycle.**

A site offset is a fixed number per site. In leave-region-out transfer the model has never seen a label at that site
or anywhere in its region, so the offset can only come from the site's description. The arm that attacked this
directly — C1-B, a learned map from the 40 static attributes onto a process head — is the *worst* temperature arm of
the nine but one (J_T 0.11932067069394484 against G1c's 0.10319632896706439). More capacity aimed at the same
description made it worse, not better.

### 1.2 The day-to-day error that remains is common-mode across unrelated families

The nine K2 arms span four unrelated families: boosted trees (G1c, G2c, G1c-Ta), a lumped air2stream ODE (Pc, Pc-Q),
an entity-aware LSTM with a process head (C1-B) or a free head (free_head_B), and a published deep net (R-TD). Their
**anomaly residuals** — what is left after the site and site-month means are removed — are correlated as follows
(`anom_resid_corr`):

| Pair | `temp_c_mean` | `temp_c_7dadm` |
|---|---|---|
| G1c ~ Pc | 0.8715018813540787 | 0.9073582922070608 |
| G1c ~ Pc-Q | 0.8603011421177943 | 0.8987143636737343 |
| G1c ~ C1-B | 0.8424816689770521 | 0.900789910201879 |
| Pc ~ C1-B | 0.8675581223942382 | 0.8972463477129669 |

A boosted tree, a differential equation and a recurrent network agree on **84–91 % of their day-to-day error.** That
is not a property of any architecture. It is the signature of a shared *input*: all of them read the same gridded
daily meteorology for the same cell and the same 40 RiverATLAS attributes, and none of them is told anything about
what the river actually did.

**The clustering then follows arithmetically.** For two arms of equal error variance with residual correlation r, the
equal-weight average has MSE factor (1 + r)/2. At r ≈ 0.87 that is 0.935 on the anomaly part, and the anomaly part is
only 19–23 % of the error, so the ceiling for pairwise averaging is about 1.3 % of the total. The record agrees to
within its own rounding, and it agrees *differentially*, which is the real test:

| Average | J_T (`J_T_incl_averages`) | Gain over G1c |
|---|---|---|
| G1c + G2c (two boosted trees) | 0.10314348015509091 | 0.05 % |
| G1c + C1-B (tree + recurrent net) | 0.10296275942902262 | 0.23 % |
| G1c + Pc (tree + ODE) | 0.10150992196528184 | 1.64 % |
| G1c + Pc-Q (tree + flow-scaled ODE) | 0.10096147151395748 | **2.16 %** |

The gain from combining is proportional to how decorrelated the partner is, and the most decorrelated partner
available — the ODE — buys 2.2 %. That is the whole of X-EW's advantage, and it is why X-EW beat every *learned*
fusion round 4 tried (A1 feature fusion 0.10274, A2 residual fusion 0.11062, cross-fitted X-STACK 0.10199): there was
no diversity left for a weight to exploit, so a parameter-free average, which cannot overfit, won.

**And a selector over such a family must be empty.** With the arms within 1 % of each other and their errors
correlated at 0.87, one arm dominates in every fold; hence A1 = R4-A nested to 17 figures. The nested selector
returning nothing is not a disappointment, it is a measurement: *the arm family has no diversity to exploit.*

### 1.3 Why `temp_c_7dadm` is consistently worse — a site-amplitude problem in temporal disguise

`temp_c_7dadm` is 0.108–0.120 against 0.094–0.107 for `temp_c_mean` across the arms. This is structural, and the
mechanism is visible in three measured quantities.

**(a) The endpoint is a 7-day low-pass filter of the daily maximum.** `T_7dadm` is the strict trailing 7-day mean of
`T_max` (`sentinel.models.hydromet.data.trailing_mean_strict(x, 7)`: NaN unless all seven days are finite). §2 H-A
verifies this identity on the development labels themselves.

**(b) Smoothing removes the part of the error the models were getting right, and leaves the bias.** Lag-1
autocorrelation of the anomaly residual, within runs of consecutive days at the same site (`lag1_anom`):

| Arm | `temp_c_mean` | `temp_c_7dadm` |
|---|---|---|
| G1c | 0.8354783248098799 | 0.9699032082437198 |
| G2c | 0.8367505728128117 | 0.9694133824504402 |
| Pc | 0.8579683312693059 | 0.9695568951448903 |
| C1-B | 0.8476520599312185 | 0.9684415897889066 |
| free_head_B | 0.8629603684169053 | 0.9682978113905067 |

On the daily mean the residual is strongly persistent (0.835–0.863); after the 7-day filter it is **0.968–0.971 for
every arm**, which is to say it is no longer day-to-day error at all — it is slow drift. A seven-day average
attenuates whatever was independent between days and passes whatever was persistent, so the error that survives is
the error no amount of day-level modelling was ever going to reach.

**(c) The consequence, in °C, is that the two bias terms grow while the anomaly term does not shrink.** For G1c
(`rmse_*_c` fields):

| Component | `temp_c_mean` | `temp_c_7dadm` | Change |
|---|---|---|---|
| site offset RMSE | 1.6357211840943844 °C | 1.8541573136396114 °C | **+13.4 %** |
| seasonal RMSE | 1.4625713645826197 °C | 1.622983122340527 °C | **+11.0 %** |
| anomaly RMSE | 1.2042178696188017 °C | 1.1848429076251763 °C | −1.6 % |
| total RMSE | 2.502966133630547 °C | 2.7341957272432325 °C | +9.2 % |

**The anomaly error barely falls under a seven-fold averaging, and both bias terms rise.** If the error were
day-to-day noise, averaging seven days would have cut the anomaly RMSE towards 1/√7 of its value. It cut it by 1.6 %.

**Why the bias terms rise is physical, and it is the actionable part.** `T_max` is not `T_mean`: the gap between them
is the diel amplitude, which is set by channel depth, riparian shading and groundwater fraction — reach properties
that are absent from the 40 RiverATLAS attributes and cannot be read off gridded meteorology. Every arm therefore
assumes a site-invariant amplitude in some form: G1c derives 7-DADMax from an instantaneous-temperature model
(`derived_1000_0.25`), and the Pc family adds a *frozen monthly offset* to a trailing mean of the predicted daily
mean (and R-SDc was to do the same, logged as deviation (j) in `r4/rsdc.py`). Asking those models for a
daily-maximum statistic is asking them for a per-site quantity they have no input for, so the request lands on the
site-offset term — which is exactly where it shows up.

**(d) And ensembling helps less on the harder endpoint,** because the cross-family residual correlation is *higher*
there (0.897–0.907 against 0.842–0.872, §1.2). The one tool that worked on the daily mean works less well where the
problem is worse.

### 1.4 One more fact, which points at the answer

**X-KNN scored 0.10282337813362369, which is lower than ALL NINE of the K2 arms, including the fully tuned G1c
(0.10319632896706238, so X-KNN is 0.361 % better) and the published deep net R-TD.** It was introduced in round 4 as
a *control* meant to be beaten, and it beat the field.

**What X-KNN is, stated correctly.** It is the frozen G1c boosted-tree recipe with the nested donor observed monthly
climatology appended as input channels — a fitted arm, not a lookup. The control it provides is therefore
*architecture-matched*: A1 and X-KNN are the same model fed donor **physics** and donor **observation** respectively,
and they differ by 0.083 %.

**What this does and does not license.** It licenses: *donor physics buys nothing over donor observation* — the
same architecture, fed a climatology instead of a calibrated air2stream series, is 0.083 % apart, which is why the
round-4 closing record says the attribution to physics is not shown. It does **not** license the stronger claim that
the estimator is irrelevant: §2.10 measures a genuine donor-climatology lookup, with no GBM, at **0.253608** — two
and a half times worse than the arms. The boosted tree is doing a great deal of work.

The argument for §3's attribute-first primary arm therefore rests on §1.1–§1.3 and on §2.2's oracle ladder, not on
this subsection. §1.4 is corroboration, and weaker corroboration than this file first claimed.

It still sharpens what a round-5 claim must survive: **X-KNN-S (§4) is the comparator to beat.** Because X-KNN is a
fitted arm, X-KNN-S must be fitted too — it is the frozen recipe with donor climatology where the donors are chosen
on the expanded attributes, at about 3.0 CPU-hours per fold, which §6 now budgets.

### 1.5 What this forbids and what it permits

- **Forbidden as a round-5 lever: another combination of the round-4 arms.** §2 H-C tests this to destruction with
  an in-sample oracle, and the oracle fails.
- **Forbidden: more capacity on the same inputs.** C1-B and free_head_B already spent it and placed 8th and 9th of
  nine.
- **Required: new information about the site** — its offset, its seasonal cycle, and its diel amplitude. This is the
  round-4 closing record's own lesson 2 ("information, not capacity"), made specific and quantified in §2.2.

---

## 2. Round-5 development evidence: where the headroom is (D1 and D2, pre-pin)

Run `scripts/eval/hydromet_r5_headroom.py`, 2026-12-15 from 16:16 EST, GPU 9 taken through
`sentinel.core.gpu.acquire_gpu` (lead's cap `[0,1,3,4,5,6,7,8,9]`; GPU 2 never requested), `nice 10`, 4 threads.
Record `$RUNS/hydromet/round5/diag/r5_headroom.json`.

It re-checks the sha256 of all 54 seed-0 `pred_scored.npz` files against the stamped K2 input manifest, works on the
K2 common cells (3,018,757 `temp_c_mean` / 3,123,883 `temp_c_7dadm` — identical to the G-S cells) and **reproduces
all nine registered K2 J_T values to within 1e-9** before computing anything new.

**Environment, recorded because it was wrong.** D1–D4 and the England schema read all ran under the `base` conda
environment, not the project's `sentinel2` (`docs/platform.md`, `docs/CONTRIBUTING_V2.md`). It was found when the
R5-S arm failed with `ModuleNotFoundError: No module named 'lightgbm'`. **The D1–D4 records stand on measurement, not
on assurance:** D1 reproduced all nine registered K2 J_T values to 1e-9 and D4 reproduced D3 to all 16 significant
figures, which are precisely the checks a cross-environment numerics difference would have broken. Everything from
the R5-S arm onward runs under `sentinel2`. The entry also corrects M6's TabPFN report to the lead — see
`hydromet_round5_deviations_01.md` **D-3**, which is the more consequential half of the finding.

**Blocks H-B, H-C and H-D are deliberately optimistic in-sample ORACLE ceilings on the development cells.** They
bound what a mechanism could ever deliver here; they estimate no generalisation and none of them is a claim. A
mechanism whose oracle ceiling does not clear the bar cannot clear it when fitted honestly — which is the reason for
computing them before any arm is fitted rather than after.

Record sha256 **`821d2aa5873ca1ce3736f9f4f351ac77595598ffeae4a2ab24fa5fd2bc9a72f5`**, runtime 381 s.

### 2.1 H-A — the endpoint identity holds

`temp_c_7dadm` equals the strict trailing 7-day mean of `temp_c_max` to **max |Δ| = 1.9073486328125e-06 °C** (that is
2^−19, the float32 storage precision) on **3,121,741 of the 3,124,114 finite 7-DADMax development cells (99.92 %)**;
the remainder are cells where the trailing window is not all-finite, as the strict rule requires. So the harder
endpoint is a deterministic functional of a daily-maximum series, and §1.3's reading is confirmed on the labels
themselves.

### 2.2 H-B — the site-level headroom is enormous

Pooled J_T on the K2 cells after an oracle removes the stated component of the error:

| Arm | as-is | oracle site offset | oracle site + month |
|---|---|---|---|
| X-EW | 0.100961 | **0.055074** | 0.020728 |
| G1c | 0.103196 | **0.057312** | 0.021473 |
| Pc-Q | 0.113114 | 0.060090 | 0.022674 |
| C1-B | 0.119321 | 0.064899 | 0.024004 |

**Removing nothing but each site's mean error takes G1c from 0.103196 to 0.057312 — a 44.5 % reduction, and far
below the bar of 0.09894224.** On the linear reading, recovering roughly a tenth of the site offset would suffice.
The site term is not a nuisance; it is where essentially all of the available improvement lives. This is the
quantitative form of round 4's lesson 2.

### 2.3 H-C — the arm family is exhausted (the decisive result)

Best combinations of the nine K2 arms, by endpoint (MSE / Var):

| | `temp_c_mean` | `temp_c_7dadm` | J_T |
|---|---|---|---|
| Best single arm | 0.095884 | 0.110509 | 0.103196 |
| Best equal pair (= X-EW) | 0.094088 | 0.107835 | 0.100961 |
| **Oracle convex, in-sample** | 0.092543 | 0.106160 | **0.09935154642545987** |
| Oracle affine, in-sample | 0.090475 | 0.104937 | 0.09770613765352901 |
| | | | *bar 0.09894224* |

**An oracle convex combination of all nine arms — simplex weights fitted on the very cells it is then scored on, which
no cross-fitted or parameter-free stack can ever match — reaches only 0.0993515 and does NOT clear the bar.** The
optimiser is verified to return something no worse than the best single arm and no worse than the best equal pair in
both endpoints, and its weights are genuinely mixed (`temp_c_mean`: G1c 0.592, Pc-Q 0.220, C1-B 0.135, G2c 0.054), so
this is not a degenerate solution.

Only the *affine* oracle clears the bar, at 0.0977061, and it does so by allowing negative weights and a global
intercept of **−0.65 °C** (`temp_c_mean`) and **−0.54 °C** (`temp_c_7dadm`) — that is, by applying a uniform warm-bias
correction that an honest cross-fitted model would have to estimate, and by a margin of only 1.25 %.

**Conclusion, which governs §3: no honest reweighting, stacking or selection over these nine arms can clear the bar.
Round 5 must change the information, not the combination.** Round 4's X-STACK (0.101995) and X-EW (0.100961) were
already close to the convex ceiling of 0.099352, which is why neither a learned stack nor a nested selector moved.

### 2.4 H-D — an apparent 7-DADMax lever, which §2.6 C-1 then withdrew

Composing `d7 = trailing7(tw_pred + A)` with an oracle per-site, per-calendar-month mean observed diel amplitude,
scored on **all 3,123,883 d7 cells (100 % of the d7 cell count)**:

| Arm | own 7-DADMax | composed with oracle amplitude | gain |
|---|---|---|---|
| G1c | 0.110509 | **0.094196** | **+14.76 %** |
| X-EW | 0.107835 | **0.093089** | +13.67 % |
| Pc-Q | 0.119658 | 0.104242 | +12.88 % |

The composed 7-DADMax (G1c 0.094196) is **better than that arm's own daily-mean endpoint** (0.095884), which inverts
the standing order of the two endpoints. Taken with the unchanged `temp_c_mean`, G1c's J_T would be
(0.095884 + 0.094196)/2 = **0.095040** and X-EW's **0.093589** — both of which clear the bar.

On its face this is the one lever whose oracle ceiling clears the bar by itself, and it is the lever §1.3 predicted.
**It does not survive its control.** The oracle amplitude is per-site and so reads the scored site's own labels, and
§2.6 C-1 shows that every amplitude an honest arm could have makes 7-DADMax *worse* than the arm's own form. The
entire gain is §2.2's site term. **H-D is reported here in full because the inference from it was wrong, and the
record should show the wrong step as well as the control that caught it.**

### 2.5 H-E — the primary hypothesis for R5-A is NOT supported on this cell

Correlation between a scored site's G1c anomaly residual and the contemporaneous observed anomaly of a nearest
labelled training-region donor, over **25,099 site-donor pairs**:

| Distance | pairs | share of pairs | median corr |
|---|---|---|---|
| 0–25 km | 2 | 0.008 % | −0.264 |
| 25–50 km | 29 | 0.12 % | −0.262 |
| 50–100 km | 265 | 1.06 % | −0.274 |
| 100–200 km | 1,694 | 6.75 % | −0.246 |
| 200–400 km | 6,036 | 24.05 % | −0.096 |
| 400–800 km | 13,776 | 54.89 % | −0.041 |
| > 800 km | 3,297 | 13.14 % | −0.077 |

Two things must be said plainly, and the second is the one that matters.

1. **The profile is real and correctly shaped.** |corr| is 0.25–0.27 inside 200 km and decays to 0.04 by 400–800 km.
   The *negative* sign is expected rather than troubling: if a model shrinks anomalies toward the seasonal mean, its
   error `pred − obs` is negative exactly when the day is anomalously warm, so the residual correlates negatively
   with any honest measurement of that day's anomaly. D2 C-2 tests that reading directly.
2. **Leave-region-out starves the mechanism by construction.** Donors must lie outside the held-out region, and the
   six LORO regions are continental in size, so the nearest admissible donor is typically hundreds of kilometres
   away: **only 1,990 of 25,099 pairs (7.9 %) are within 200 km, and 68.0 % are beyond 400 km**, where the
   correlation has decayed to −0.04. The signal exists precisely where this experimental design does not let the
   model look.

**So R5-A as conceived is weak on the LORO-dev cell.** It is demoted from primary to conditional in §3, and the
condition is D2 C-2's raw-coherence measurement.

> **§2.6 C-2 revises reading 2 of this subsection.** The spatial signal is in fact *strong* (a donor at 400–800 km
> tracks 36 % of the scored site's anomaly variance), so "the signal exists precisely where the design does not let
> the model look" is **not** the right account. The correct account is that the regional signal is already supplied
> to the model by its gridded meteorology, so the donor's *marginal* contribution to the residual is small. The
> conclusion — R5-A stays demoted — is unchanged; the reason is different and better. This paragraph is left standing
> rather than rewritten so that the correction is visible rather than silent.

This is an instance of the round-4 discipline working as intended: the mechanism was bounded for about 6 GPU-minutes
before any arm was fitted, instead of after eighteen fits and a gate.

### 2.6 D2 — the two confound controls. Both resolve against the arms they were testing

Run `scripts/eval/hydromet_r5_confounds.py`, 2026-12-15 from 16:27:13 EST, **GPU 8** through
`sentinel.core.gpu.acquire_gpu`, `nice 10`, 4 threads, 407 s. Record
`$RUNS/hydromet/round5/diag/r5_confounds.json`, sha256
**`ba989ae55329599a3c06abd1ca784b97658f9374d3e92d08d929f6a329934d56`**. Same pool, same cells, same variances as D1
(`temp_c_mean` 65.33784540372167, `temp_c_7dadm` 67.64910007077526; 3,123,883 d7 cells).

#### C-1 — H-D's composition gain is site information, not composition. **R5-B is dropped.**

7-DADMax MSE/Var after composing `d7 = trailing7(tw_pred + A)` with A weakened, step by step, from the D1 oracle down
to what an honest arm could have:

| Amplitude A | Available to an honest arm? | G1c | gain vs own d7 | X-EW | gain |
|---|---|---|---|---|---|
| *(the arm's own 7-DADMax)* | — | 0.110509 | — | 0.107835 | — |
| `A_const` — one global constant | yes | 0.114891 | **−3.97 %** | 0.111261 | −3.18 % |
| `A_month` — global per calendar month | yes | 0.112899 | **−2.16 %** | 0.110256 | −2.25 % |
| `A_region_month` — nearest training region × month | yes | 0.120971 | **−9.47 %** | 0.118605 | −9.99 % |
| `A_site_month` — **per site** × month (the D1 oracle) | **no — reads the scored site's labels** | 0.094196 | +14.76 % | 0.093089 | +13.67 % |

**Every amplitude an arm could actually have makes 7-DADMax worse than the arm's own existing form.** The share of the
oracle gain that is honestly reachable is **−0.641 for G1c and −0.730 for X-EW** — negative, not merely small. The
whole of H-D's +14.76 % is the per-site term, which is to say it is §2.2's site headroom wearing a different hat,
exactly as §2.4 warned.

Two further readings, both useful:

- **G1c's existing `derived` form is already better than any site-invariant composition.** The round-3 recipe is not
  leaving anything on the table here; it is ahead of the obvious alternatives.
- **`A_region_month` is the worst of the three, worse even than a single global constant.** Diel amplitude is
  therefore *not* regionally coherent — it is a reach-scale property. Which is the same conclusion as everything
  else in §1 and §2: what is missing is a reach-scale site description.

**Consequence: R5-B is dropped from this amendment** and moved to §3's "not proposed" list. D2 cost about 0.2 GPU-h
and removed an arm that would have cost roughly 0.8 GPU-h to fit and would have been a plausible-looking preregistered
mistake.

#### C-2 — R5-A's signal is real, but it is already inside the model's inputs

| Control | Value |
|---|---|
| `own_anom` — corr(G1c residual, the scored site's OWN observed anomaly), median over 1,232 sites | **−0.5127** (mean −0.4767; q10 −0.7387, q90 −0.1450) |
| `shrinkage` — slope of observed anomaly on predicted anomaly, median over 1,232 sites | **0.9824** (mean 0.9195; q10 0.5413, q90 1.1975) |

The negative sign of §2.5 is explained and is **not** a pathology: the slope is 0.982, so the model is essentially
unbiased in the scale of its anomalies. The residual is `pred − obs`, so the observed anomaly enters it with a minus
sign, and any part of the anomaly the model does not explain shows up as a negative correlation. The sign was never
the issue; the magnitude is.

**Raw spatial coherence of the day-to-day anomaly — independent of any model, so it cannot be a G1c artefact:**

| Distance | pairs | share of pairs | corr(own anomaly, donor anomaly) | variance share | corr(residual, donor anomaly) |
|---|---|---|---|---|---|
| 0–25 km | 2 | 0.008 % | +0.596 | 0.355 | −0.264 |
| 25–50 km | 29 | 0.12 % | **+0.838** | 0.701 | −0.262 |
| 50–100 km | 265 | 1.06 % | +0.790 | 0.624 | −0.274 |
| 100–200 km | 1,694 | 6.75 % | +0.700 | 0.489 | −0.246 |
| 200–400 km | 6,036 | 24.05 % | +0.668 | 0.446 | −0.096 |
| 400–800 km | 13,776 | 54.89 % | +0.603 | 0.363 | **−0.041** |
| > 800 km | 3,297 | 13.14 % | +0.454 | 0.206 | −0.077 |

**The weather signal is strongly coherent in space** — a single donor gauge 400–800 km away still tracks 36 % of the
scored site's day-to-day anomaly variance, and one at 25–50 km tracks 70 %. So §2.5's pessimism about the *signal*
was wrong, and this is the correction.

**But the marginal information is small, and the reason matters.** If the donor carried information *independent* of
what the model already has, then corr(residual, donor) would be about corr(own anomaly, donor) × corr(residual, own
anomaly). At 400–800 km that product is 0.603 × (−0.513) = **−0.309**; the measured value is **−0.041**, which is
**13 % of it**. At 100–200 km the product is −0.359 against a measured −0.246, or 69 %.

**Reading: G1c already receives the regional weather anomaly through its gridded meteorology, so a donor gauge is
largely redundant with the model's own inputs. What survives in the residual is local, not regional.** At short range
some marginal information does remain (69 % of the naive prediction) — but that is where the leave-region-out design
puts only 7.9 % of admissible pairs.

**Consequence: R5-A stays demoted, and it does not meet the §3 condition** (median donor-to-site *residual*
correlation within 200 km above 0.4: measured 0.246–0.274 in magnitude). Its demotion now rests on a measured
redundancy rather than on an absence of signal, which is a better-founded reason and a more useful one to carry into
any later round.

### 2.7 D3 — the expanded attributes DO carry site information the stamped 40 omit

Run `scripts/eval/hydromet_r5_attr_screen.py`, 2026-12-15, **GPU 9** through the lock helper, `nice 10`, 4 threads,
349 s. Record `$RUNS/hydromet/round5/diag/r5_attr_screen.json`, sha256
**`55b8854e4d67b3dfb322b94e76977e4db6fd8ffe8cd9faa6dec387213910cbe5`**.

A climatology-only arm: each scored site's per-calendar-month climatology predicted from the **training-region**
sites' attributes (fold k's fit set is every pool site outside region k with ≥ 365 daily means; 843–1,108 fit sites
per fold), then scored as a standalone prediction on the K2 common cells. Run on the stamped 40 attributes and on
those 40 plus 44 further columns of the same RiverATLAS product. **All 44 are present and have zero missingness
across the 5,313 kept pool sites, and the join resolves 5,313 of 5,313.**

| Attribute set | Estimator | `temp_c_mean` | `temp_c_7dadm` | J_T |
|---|---|---|---|---|
| 40 (stamped) | kNN, w = 1/(d+0.1), n_d = 10 | 0.266772 | 0.276656 | 0.271714 |
| **84 (expanded)** | kNN, same weighting | 0.229932 | 0.236346 | **0.233139** |
| | | | | **+14.20 %** |
| 40 (stamped) | ridge | 0.178516 | 0.169847 | 0.174182 |
| **84 (expanded)** | ridge | 0.150791 | 0.154865 | **0.152828** |
| | | | | **+12.26 %** |

**The expanded attributes improve the site description by 12–14 %, consistently across two estimators with quite
different inductive biases, on essentially the full development cell set** (kNN 3,017,270 of 3,018,757 `temp_c_mean`
cells, 99.95 %; ridge all of them). The ridge penalty was chosen on a held-out 20 % of each fold's fit sites and
landed on 1.0 or 10.0 in every one of 144 month-fold-set solves, never on 100 or 1000, so the result is not an
artefact of heavy shrinkage masking the wider set.

**What this does and does not establish.**

- **It clears R5-S's precondition on the US side.** The extra columns carry real, non-redundant site information. This
  was the one thing that had to be true for the round to be worth running, and it is true.
- **It is not a projection of R5-S's gain.** A climatology-only arm has no day-to-day term, so it scores 0.152828
  against G1c's 0.103196 — about 48 % worse — and the full arms already recover much of the site description through
  their other inputs. How much of a 12–14 % site-description gain survives into a full arm is exactly what D4 would
  measure, and this file does not guess at it. For orientation only, and explicitly not as a prediction: the site
  and seasonal terms are 77–82 % of the error (§1.1), so a gain of this size on that part would be material against a
  3.84 % shortfall, which is why the round is worth running at all.
- **It says nothing about England.** The screen is US-only. The England schema precondition (§3) is untouched and
  remains the first thing the lead must rule on.

### 2.8 The England schema read — the precondition is MET

Authorised by lead ruling 01 (row `3c3be2d39ad5`), **pinned and registered before it ran** under round-5 code-pin
entry v1 (`hydromet_round5_code_pins_v1.json`, sha256 `3c8e7acda4e9bed2753e8abd2359bbaea6ac7ac4a2bcffdd5aa76693a4b24b3d`,
row `2f249124e0f6`). Reader `scripts/data/hydromet_r5_ea_schema_lock.py`; lock
`docs/preregistration/hydromet_round5_ea_schema_lock.json`, 0444, sha256
**`fe9ff15a65bd4ce9f5a9915d2837aa81d9500bd437a2ac87fa31d14ae492fdde`**, registry row **`036e8c2c29ed`**,
`label_values_read: false`.

**How the bound is enforced, not merely promised.** The reader touches the **parquet footer only**: `schema_arrow`
for names and types, `metadata.num_rows`, and the row-group column statistics' `null_count` summed to a whole-file
per-column non-null count. It contains no `read()`, `read_row_group()`, `to_pandas()`, `iter_batches()` or any other
decoding call, so no value column is ever materialised — the reader refuses rather than selects. That is checked
rather than asserted: on every run, before the England file is opened, the reader re-parses **its own source** with
`ast` and exits if any value-decoding call appears in it; a planted `pf.read()` was confirmed to trigger the refusal.
The one excluded call is the byte-level `fh.read()` that hashes the file for provenance, as the U-1 lock did, and the
exclusion is itself asserted to cover that single call and nothing more. The lock records the ruling's forbidden list
verbatim so a later reader can check the scope rather than trust it.

**Result:**

| Question | Answer |
|---|---|
| Columns in the England extract | **296** (the US extract has 298) |
| Whole-file rows | 18,143 |
| Columns with null statistics in the footer | 296 of 296, so no non-null count is unknown |
| Stamped 40-attribute schema present | **40 of 40** — a check on the file's identity, not a new fact |
| The 44 columns R5-S adds: present | **44 of 44** |
| …of those, present but entirely null | **0** |
| **R5-S precondition met** | **yes** |

**So R5-S is not withdrawn, and the arm is England-transferable in principle.** Two caveats kept on the record: the
England extract has 296 columns against the US extract's 298, so the two are not column-identical and any later use of
a column outside the 84 must re-check; and presence with a non-zero non-null count is not the same as adequate
coverage at the sites that matter — a per-site breakdown is forbidden and was not taken, so **coverage at England
stations remains unmeasured by design** and must not be assumed when the T-E look is eventually specified.

### 2.9 D4 first stage — the gain is INFORMATION, not capacity, and a 17-column subset beats all 44

Run `scripts/eval/hydromet_r5_d4_controls.py` under code-pin entry **v2**, **GPU 9** through the lock helper,
`nice 10`, 4 threads, 364 s. Record `$RUNS/hydromet/round5/diag/r5_d4_controls.json`, sha256
**`ab7dc0e2be2f54507f1af51771020df7b22404bbbd0460636c1c048dfc5e8534`**.

D3 said the wider attributes help. It could not say *why*: 44 extra columns also add 44 degrees of freedom. This runs
the ladder with everything else fixed, where `expanded_perm` is the 84-column matrix with the **44 added columns
permuted across sites** under one fixed permutation — marginals, column count, estimator and degrees of freedom all
preserved, only the site-to-attribute correspondence destroyed.

**Defect check first:** `base40` and `expanded` reproduce D3 to **all 16 significant figures** (kNN
0.2717139632145795 and 0.23313866764758406; ridge 0.1741815656509847 and 0.15282767809094144), so what follows is a
result and not a difference in plumbing.

| Attribute set | added cols | kNN J_T | vs base40 | ridge J_T | vs base40 |
|---|---|---|---|---|---|
| base40 | 0 | 0.271714 | — | 0.174182 | — |
| **expanded_perm** (site order shuffled) | 44 | 0.316273 | **−16.40 %** | 0.171062 | **+1.79 %** |
| **expanded_subset** (soil-water + storage) | **17** | 0.286706 | −5.52 % | **0.151663** | **+12.93 %** |
| expanded | 44 | 0.233139 | +14.20 % | 0.152828 | +12.26 % |

**Capacity share of the full gain: −1.155 (kNN) and +0.146 (ridge).**

Three readings, and the first is the one that matters.

1. **The gain is information.** Under the distance-based estimator, permuting the added columns is **worse than not
   having them at all** (−16.40 %): 44 columns of site-uncorrelated values corrupt the donor metric and pull in the
   wrong neighbours, so capacity contributes *negatively*. Under ridge, permutation buys a small real but minor
   +1.79 %, so **85.4 % of ridge's gain is information and 14.6 % is capacity.** R5-S has passed the control that
   would have killed it, on both estimators, in the same direction.
2. **A 17-column principled subset beats all 44, on the better estimator.** Ridge (0.151663) is the strongest
   configuration measured anywhere in D3 or D4, and it uses only the 12 monthly soil-water columns and the five
   upstream river/lake volume terms. Fewer columns, slightly more information, and materially less to go wrong in
   England transfer. **§3 is revised to make the 17-column subset R5-S's primary configuration and the 44-column
   set its sensitivity**, which is the opposite of the usual direction of travel and is the better arm for it.
3. **The two estimators disagree about the subset, and that is informative rather than awkward.** For kNN the
   subset is *worse* than base40 (−5.52 %) because 17 soil-water and storage columns dominate a Euclidean donor
   metric; kNN needs the full set to stay balanced. A distance-based arm and a regression arm therefore want
   different attribute sets, which is a real design constraint on R5-S and is recorded here rather than discovered
   during the screen.

**What is still not established.** This remains a climatology-only arm, scoring 0.151663 against G1c's 0.103196. It
measures the *site description*, which is 77–82 % of the error, not an arm that competes. Whether a full arm converts
a 13 % site-description gain into a J_T below both the bar and 0.0993515 (criterion 5, §5) is what the remaining D4
stages and G-T decide, and nothing here anticipates that.

### 2.10 CORRECTION — X-KNN is a fitted arm, not a lookup. Caught by a self-validation that refused to write

**What happened.** The X-KNN-S stage (`scripts/eval/hydromet_r5/xknn_s.py`, pinned in entry v4, row `e372cdbc9cfe`)
was written on the understanding that X-KNN was a donor-climatology **lookup**: find the 10 nearest air2stream donors
in standardised attribute space, weight them 1/(d+0.1), and take their observed train-block monthly means. The script
carries a self-validation: the 40-attribute configuration must reproduce the registered X-KNN J_T
(`0.10282337813362369`, row `89e24968bd4a`) to 1e-9, because if it does not, the expanded numbers are a
reimplementation artefact.

**It did not reproduce, and the script refused to write anything:**

```
base40 J_T 0.2536079117949074 against registered 0.10282337813362369: |diff| = 1.508e-01
base40 does not reproduce the registered X-KNN J_T to 1e-9. ... nothing is written.
```

**The reason, established from the frozen code and the run records.** X-KNN is **a fitted LightGBM arm**:
`scripts/train/hydromet_r4_pigbm.py` lists it among four arms and documents it as "+ the nested donor observed
monthly climatology (`pigbm.nested_donor_climatology`) **instead of a1's series**" — the frozen G1c recipe with the
climatology appended as input channels. Its `info.json` confirms a fit: `n_columns` 92, `cpu_h` 3.02 per fold,
`fixed_selection` true, the G1c `selected` forms. The climatology is X-KNN's **input**, not its output.

**What this corrects.** An earlier revision of this file, and the summary M6 sent the lead, described X-KNN as "a
lookup table with no fitted model" that "beat all nine arms", and §1.4 built an argument on it that the estimator was
not what binds. **Lead ruling 01 (row `3c3be2d39ad5`) repeats that characterisation, so the correction needs to reach
the ruling as well as this file.** The error was mine: I inferred the mechanism from the closing record's one-line
gloss "donor observed climatology" without reading the arm's trainer.

**What survives, what does not, and one thing gained.**

| Claim | Status |
|---|---|
| X-KNN J_T 0.102823, lower than all nine K2 arms | **Stands** — registry row `89e24968bd4a` |
| A1 beats X-KNN by only 0.083 %, so donor physics buys nothing over donor observation | **Stands, and is now better founded**: A1 and X-KNN are the SAME architecture fed physics vs observation, so the comparison is architecture-matched |
| "A lookup table beat the field, therefore the description binds and not the estimator" | **WITHDRAWN** |
| The §1 diagnosis (error decomposition, 84–91 % common-mode residuals, H-B, H-C) | **Untouched** — it comes from the registry and the round-4 diagnosis record, not from this |
| D3/D4's +12–14 % | **Untouched** — those compare base40 against expanded *within one arm*, so the misreading does not enter |

**The thing gained.** The failed run measured something round 4 never did: a genuine donor-climatology lookup, no
GBM, on the same cells. **J_T 0.253608** (base40 donors; 0.228613 expanded, 0.274249 subset, 0.300561 permuted; 839–1094
donors per fold). Against the arms' ~0.103 that is **2.5× worse**, so the boosted tree contributes a great deal and
the estimator is emphatically not irrelevant. These numbers are reported here only as the correction's evidence; the
script wrote no record and registered nothing, by its own refusal.

**Consequence for D4.** X-KNN-S must be a **fitted** arm to be the comparator G-T names — the frozen recipe with
donor climatology, donors chosen on the expanded attributes, about 3.0 CPU-hours per fold. §6's budget is revised.
The lookup version is not a substitute and is not carried forward.

**Process note.** The assertion that caught this cost four lines and one wasted 4-minute run. It is the same
discipline as §2.6 and it caught a misreading that had already propagated into a stamped ruling. **Any D4 arm that
reconstructs a round-4 quantity must reproduce that quantity before its new numbers are believed**, and that is now
how the remaining stages are built.

---

## 3. Round-5 candidate arms

**The arms below are ordered by §2's measured headroom, not by how interesting they are.** H-B puts 44.5 % of the
error in the site term, H-C proves the existing family cannot be recombined into a pass, H-D puts 14.8 % in the
7-DADMax composition, and H-E demotes the mechanism this file originally led with.

> **Condition of ruling 01, stated as the ruling requires it to be: ROUND 5 IS A SINGLE-ARM ROUND, AND IF R5-S
> FAILS, THIS LINE ENDS.** No reserve arm is held back for promotion after a failure. R5-B is withdrawn and R5-A is
> demoted on the measurements in §2.6, not parked for revival; R5-C is a cheap secondary that tests §1.2's
> arithmetic and is not a successor to R5-S. Round 4's arm family grew to nine precisely by promoting reserves after
> disappointments, and that is the failure mode this condition forecloses. **A G-T failure is reported as the end of
> the physics-hybrid line for SENTINEL-Hydro, not as the occasion for a round 6.**

### R5-S Expanded common-schema statics (PRIMARY, and the only arm)

**The mechanism.** Widen the static attribute set that every arm reads, from 40 attributes to a principled, larger
subset of the same global product, chosen to carry the site properties §1 and §2 identify as missing: subsurface and
storage contribution, and the seasonal shape.

**The finding that motivates it.** The round-3/4 arms read exactly 40 static attributes
(`configs/hydromet_sota/r3/round3_config.json`, `schema.static`). The source table
`processed/hydromet_sota/riveratlas_us_sites.parquet` holds **10,168 sites × 298 columns: 40 used, 258 unused.** The
40 were not chosen as the best predictors of stream temperature — the config states their basis plainly
(`static_source`: "`sentinel.hydromet_sota.ea_data.COMMON_STATIC` minus the two columns below", i.e. lat/lon) — they
are the **US↔England common schema**, selected in round 2 so that the same columns exist in both domains. Among the
258 unused columns are:

| Unused attribute group | Why it bears on the diagnosis |
|---|---|
| `swc_pc_c01`…`c12` — **monthly** soil water content | The nearest RiverATLAS proxy for subsurface/baseflow contribution, and it is monthly, so it speaks to the seasonal term (34 % of the error) as well as the site term |
| `tmp_dc_c01`…`c12` — **monthly** air-temperature climatology | The 40 carry only annual mean, max and min (`tmp_dc_cyr/cmx/cmn`). The seasonal error component is 34 %; the arms are given no monthly site climatology |
| `riv_tc_usu`, `lkv_mc_usu`, `ria_ha_usu` — upstream river volume, lake volume, river area | Upstream water **storage**, hence thermal inertia — named in round 4's closing-record lesson 2 and absent from the 40 |
| `dis_m3_pmn`, `dis_m3_pmx` — modelled min/max monthly discharge | Flow-regime variability. These are RiverATLAS **modelled** values of the same class as `dis_m3_pyr`, which the 40 already use, so they raise no sensor-input question |
| `inu_pc_*` — inundation extent | Floodplain and wetland connectivity |
| `gla_pc_cse/use`, `wet_pc_c01`…`c09`, `clz_cl_cmj` | Glacier fraction (material in R5 and R6), wetland class, climate zone |

**Why this is the primary arm.** It is information, not capacity, which is round 4's lesson 2; it aims at the exact
component H-B measures as holding 44.5 % of the error; it costs almost nothing beyond refitting; and unlike StreamCat
(see below) it stays inside the one global product that both domains already use.

**The precondition the lead must resolve first, and it is a hard one.** The 40-column schema exists *because* it is
the set verified to be present in both domains. The England-side extract is
`processed/ea_wq_sonde/riveratlas_gb.parquet`, which lies under the **England data prefix** that M6 code may not read
(`ea_wq_sonde`; R4-D1). **I have not opened it and this file reports nothing about its contents.** So:

> **Whether the proposed extra columns are populated in the England extract is UNVERIFIED. R5-S must not be fitted
> until that is settled, because an arm built on columns England lacks would earn no England test and would have to
> be rebuilt.**

The clean way to settle it is a **column-names-and-null-counts-only read**, registered exactly as the U-1 keys-only
lock was (`f2195f5a0fc6`, `label_values_read: false`): no label, observation, forcing or prediction value is read,
only the schema. **I request the lead's ruling on that procedure before D2-S.** Until it is granted, R5-S is
specified but not run.

**Parity, which is not optional here.** Widening the statics for one arm only would be an unfair comparison. Under A4
the expanded set goes to **every comparator that reads statics** — G1c, G2c, G1c-Ta, C1-B, free_head_B, the Pc/Pc-Q
donor selection and X-KNN's donor selection — and all of them are refit on it. The comparison that decides the round
is expanded-statics arm against expanded-statics comparators, with the 40-column results carried alongside as the
reference. §6 budgets the refits.

**Not proposed: StreamCat.** `processed/catchment/streamcat_sites.parquet` (6,516 sites × 189 columns) carries
`bficat`/`bfiws` (baseflow index) and `damnidstorcat/ws`, `damnrmstorcat/ws` (upstream dam storage) — precisely the
attributes lesson 2 names, and it is already a pinned project data manifest used elsewhere in M6
(`sentinel/hydromet_sota/data.py`). **It is nevertheless excluded, because StreamCat is NHDPlus-based and therefore
US-only.** An arm that reads it could never be evaluated on the England T-E block, which is the test this campaign
exists to earn. It is noted here so the option is on the record with its reason, and it would become relevant only if
the lead ever redirected the claim to a US-internal cell.

### R5-B Amplitude composition for 7-DADMax — **WITHDRAWN before any fit** (D2 C-1)

This arm was co-primary in the first draft of this file, on the strength of H-D's +14.76 % oracle ceiling. **D2 C-1
withdrew it**: every amplitude an honest arm could have — a global constant, a global per-month value, or the nearest
training region's per-month value — makes 7-DADMax *worse* than the arm's own existing form, by 2.2 % to 9.5 %, and
the honestly-reachable share of the oracle gain is **negative** (−0.641 for G1c, −0.730 for X-EW). H-D's gain was the
per-site term, which §2.2 already counts; composing through a site-invariant amplitude is not a second lever but a
worse way of spending the first one.

It is recorded here rather than deleted, with its measurements, so that it is not re-proposed in a later round. See
§2.6 C-1.

### R5-A Day-resolved spatial anomaly transfer (DEMOTED, not requesting compute)

**The mechanism.** Give the model, as dynamic input channels, the **contemporaneous observed temperature anomaly of
the nearest labelled sites in the training regions** — that day's regional departure from normal, measured at gauges
the fold is allowed to read.

**Why this is not round 4 again.** Round 4's two donor arms both used donors selected in 40-dimensional *attribute*
space, and neither carried a day:

- **A1** fed a *modelled* donor series (nested out-of-region donor air2stream). Its information content is the
  donors' calibrated parameters plus the same gridded meteorology — not an observation.
- **X-KNN** fed the donors' *observed monthly climatology*. A climatology is by construction the same every year, so
  it cannot express "this basin ran 3 °C warm this week".

A1 beat X-KNN by 0.083 %, which is why the round-4 closing record records that the attribution to physics is not
shown. **Neither arm was ever given a day-resolved observation.** The reasoning was that the day-to-day error is
84–91 % common-mode across families (§1.2), and a synoptic weather anomaly is spatially coherent, so a nearby gauge's
observed anomaly today should measure the common-mode term every family is missing.

**Why it is demoted: §2.5 measured this and the design will not support it.** The correlation profile has the right
shape and a usable magnitude inside 200 km (|r| 0.25–0.27), but **leave-region-out forces donors across a
continental-scale region boundary, so only 7.9 % of 25,099 admissible site-donor pairs are within 200 km and 68.0 %
are beyond 400 km, where |r| has fallen to 0.04.** The information exists where this experimental design forbids the
model to look. The mechanism is not refuted as physics; it is unmeasurable on the LORO-dev cell, which for a
preregistered round amounts to the same thing.

**R5-A therefore runs only if** D2 C-2's raw-coherence control (§2.6) shows the near-distance signal is both larger
than §2.5 suggests and reachable by enough scored sites to move a pooled metric — concretely, if the median
donor-to-site anomaly correlation within 200 km exceeds 0.4 **and** at least a quarter of scored sites have an
admissible donor within that range. On present evidence neither is likely, and **this file does not ask the lead to
approve compute for R5-A.** It is specified so that the measurement is on the record and the arm is not re-proposed
from scratch in round 6.

**Leakage control, stated before any fit.** For fold k, donors are drawn only from sites **outside region k**, which
is the set whose labels fold k already trains on. A scored site's own label never enters its own channels, at any
lag. Donor anomalies are formed against the *donor's* own site-month climatology, computed from the donor's
train-block observations only. This is the same nested (k, j) discipline already implemented and tested in
`r4/donor_phys.nested_predict`, and it is verified by the same label-perturbation test
(`tests/test_hydromet_r4_donor_phys.py` pattern): perturbing a region-k label must leave every region-k input channel
bit-identical.

**Two variants, deliberately separated so the gain can be attributed:**

- **R5-A1** — the day-resolved donor anomaly channels added to the **frozen G1c recipe**, exactly as A1 added the
  donor series (`r4/pigbm.add_series`: same day plus trailing 7- and 30-day means). Same model, one new input. If
  this moves J_T, the gain is information.
- **R5-A2** — the same channels given to a **sequence arm** (the EA-LSTM trunk of C1-B/free_head_B), which can use a
  donor anomaly jointly with the forcing history rather than as a per-cell feature.

**What the demotion demonstrates.** The mechanism was specified, bounded and set aside for about six GPU-minutes of
diagnostic work, before any arm was fitted. Round 4 reached the equivalent conclusion about A1 after eighteen fits
and a gate. That ordering is the procedural point of §2 and it is the practice this file asks to continue.

### R5-C Residual decorrelation (secondary, cheap)

Train members of one family on deliberately disjoint input subsets so that their residuals are *less* correlated than
0.87, and average them. §1.2 makes this a direct test: if the ensembling gain really is governed by (1 + r)/2, then
lowering r is the only way to raise the gain from a fixed family. Cost is small and the result is informative either
way.

### Not proposed, with reasons

- **Any further reweighting, stacking or selection over the round-4 arms.** §2 H-C bounds it with an in-sample
  oracle; §1.2 explains why.
- **Any larger network on the existing inputs.** C1-B and free_head_B are the measurement (8th and 9th of nine).
- **R5-B amplitude composition.** Withdrawn by D2 C-1 before any fit; see §3 and §2.6.
- **R5-A day-resolved donor anomaly.** Demoted by D1 H-E and D2 C-2; the donor signal is strong but redundant with
  the gridded meteorology the arms already read. No compute requested.
- **R-SDc.** Its ≈50 GPU-h approval was conditional on G-S passing, and G-S stopped. It is not revived here.
- **Observed discharge, stage or gauge height as an input.** Refused by `SENSOR_PATTERN` in
  `sentinel/models/hydromet/data.py`, which excludes `discharge|gage|stage` from inputs. Round 5 does not seek to
  relax that. Note the distinction R5-S depends on: RiverATLAS `dis_m3_*` columns are **modelled** long-term
  discharge statistics of the same class as `dis_m3_pyr`, which the stamped 40-attribute schema already uses, and are
  not in-situ measurements. Every added column is nevertheless screened against `SENSOR_PATTERN` in D3, and the
  screen's result is reported with its denominator.
- **TabPFN, in any role, including as a yardstick.** `LEAD_RULING_NO_TABPFN_20261208_rev1.md`. A scan of all M6 code,
  scripts and configs (`sentinel/models/hydromet/`, `sentinel/hydromet_sota/`, `scripts/*/hydromet*`,
  `configs/hydromet_sota/`) returns **0 matches** for `tabpfn`.

---

## 4. Comparators and controls (nothing weakened)

Every comparator is published or already stamped, and every comparison is on the **same data, the same six LORO-dev
folds, the same early-stopping groups, the same preprocessing and the same compute budget** (A4 parity, as round 4).

**Comparators carried forward unchanged**, on the round-5 gate's own common cells: G1c, G1c-Ta, G2c (tuned boosted
trees); Pc, Pc-Q (regionalised air2stream); C1-B, free_head_B; R-TD (published); **X-EW** and **X-STACK**; and
**X-KNN**.

**Comparators refit on the expanded statics (R5-S parity requirement, §3).** Every comparator above that reads
statics is refit on the expanded set, and **the gate compares expanded against expanded.** The 40-column results stay
in the record as the reference point, never as the opponent. Naming them explicitly, because this is where an unfair
comparison would otherwise creep in: G1c, G1c-Ta, G2c, C1-B, free_head_B, the Pc and Pc-Q donor selection and
parameter network, and X-KNN's donor selection.

**New controls, required for R5-S to mean anything:**

| Control | What it isolates |
|---|---|
| **X-KNN-S** — the frozen G1c recipe fed the donor observed monthly climatology, with donors selected on the **expanded** attribute set (a FITTED arm, about 3.0 CPU-h per fold — not a lookup; see §2.10) | Whether R5-S's gain needs R5-S. X-KNN on the stamped 40 already beat all nine K2 arms at 0.102823; if X-KNN-S matches R5-S, the round's result is "better donor selection", not a new method. **This is R5-S's real opponent.** |
| **R5-S-PERM** — the identical arm with the *added* attribute columns randomly permuted across sites, keeping their marginal distributions | Whether the gain is the attributes' **information**, or merely the extra columns' capacity and the refit noise. **D4 has run this on the climatology arm: capacity share −1.155 (kNN) and +0.146 (ridge), so the gain is information.** It is repeated on the full arm, where the degrees of freedom are larger and the answer could differ |
| **R5-S-SUBSET** — the 17-column subset (12 monthly soil-water + 5 upstream storage terms) against the full 44 | Whether a principled subset suffices. **D4 has already run this on the climatology arm: the subset WINS on ridge (0.151663 against 0.152828) and loses on kNN (−5.52 % against base40).** Under §3 the subset is now R5-S's primary configuration and the 44-column set its sensitivity |

R5-S is reported as a success only if it beats X-EW *and* X-KNN-S *and* R5-S-PERM. The round-4 lesson is explicit and
is adopted here: **beat the parameter-free ensemble and the no-model control, not only the strongest single
baseline.** R5-S-PERM is the control round 4 lacked, and §2.3 is why it is needed: with an oracle recombination of
the old family sitting at 0.0993515, a 1–2 % move is within the range that extra columns and refit noise could
manufacture.

---

## 5. Development protocol, the gate, and the bar

Round 4's shape is kept because it worked: it stopped a weak result before it reached a test set.

**Stages.**
- **D1 — headroom** (§2). Done, pre-pin. Its result stands: the old family is exhausted (H-C) and the headroom is in
  the site term (H-B) and the 7-DADMax composition (H-D).
- **D2 — confound controls** (§2.6). Done. C-1 **withdrew R5-B**; C-2 confirmed **R5-A stays demoted**. Both arms
  were removed before a single fit, for about 0.2 GPU-h.
- **D2-S — the England schema check** (§3, R5-S). **Blocked on the lead's ruling.** Column names and null counts only,
  registered as the U-1 lock was, with `label_values_read: false`. **No arm is fitted before this resolves**, because
  the England-transferability of the expanded schema is the precondition for the whole arm.
- **D3 — input build and the US-side attribute screen.** **Done; result in §2.7, and it is positive**
  (`scripts/eval/hydromet_r5_attr_screen.py`, GPU 9 through the lock helper). It builds the expanded
  static matrix for all six folds and runs the cheapest decisive test of R5-S that needs no arm and no air2stream
  calibration: predict each scored site's own site-month climatology from the **training-region** sites' attributes,
  score it as a standalone climatology-only arm on the K2 cells, and do it twice — once on the stamped 40 attributes
  and once on 44 further columns of the same RiverATLAS product (all 44 verified present, none duplicating the 40,
  joining 5,313 of 5,313 kept pool sites). Both a kNN with the frozen X-KNN weighting and a ridge are used, so the
  answer does not rest on one estimator.

  **This screen is US-only and earns nothing; its sole purpose is to answer "do the extra columns carry site
  information at all" before the lead is asked to rule on the England schema read.** If the expanded set does not
  improve the climatology arm, R5-S is dead, the England question is moot, and this amendment should not be stamped.
  **D3 returned +14.20 % (kNN) and +12.26 % (ridge), so the precondition is met on the US side** and the stages
  below proceed.
- **D3b — the full input build**, only if D3 is positive: a column-level screen against `SENSOR_PATTERN` (no in-situ
  measurement may enter), a missingness report per column with its denominator, and a standardisation fitted on each
  fold's training pool only.
- **D4 — screen,** seed 0, six folds: R5-S, X-KNN-S, R5-S-PERM, R5-S-SUBSET, the refit comparators, and R5-C.
- **REPRODUCE BEFORE YOU REPORT** (erratum `e8c2c99778e4`, generalised). **Every D4 stage that reconstructs a
  round-4 quantity must reproduce that quantity before any new number from it is believed.** It is built into the
  code, not left to discipline:
  - the R5-S arm's `--config base40` **is** the gate — fitted on the stamped 40 columns it must reproduce round-3
    G1c's registered predictions for its fold (`temp_c_mean` bit-identical; `temp_c_7dadm` within max |Δ| 0.0949 °C
    and RMS 0.0046 °C, the refit noise measured at row `297f3ed84691`). A failing gate writes its comparison and
    **exits without writing predictions**, and an `expanded` run **refuses to start** until a passing gate exists for
    its own fold;
  - X-KNN-S must reproduce `0.10282337813362369` (row `89e24968bd4a`).

  This rule has already paid for itself twice: §2.6 withdrew two arms before a fit, and §2.10 caught a misreading
  that had reached a stamped ruling.
- **G-T — the gate, run ONCE.** Script fixed and pinned before it runs; `--register` once; no retry and no rescore.

**The gate G-T.** Let J* be the best comparator ensemble on the gate's own common cells, computed on the **expanded**
statics for parity, J* = min(X-EW, X-STACK, X-KNN-S), and m the margin, fixed before any round-5 arm number is
computed by the round-4 rule m = max(0.02, δ / J_T(G1c)) where δ is the nested-selection spread. The primary arm
passes only if **all** of:

1. **J_T ≤ (1 − m) · J\***;
2. **both endpoints** below G1c and below J*'s argmin — round 4 failed here, and §1.3 says 7-DADMax is where a
   mechanism must prove itself;
3. better than G1c on **≥ 4 of 6 folds**;
4. below **X-KNN-S** and below **R5-S-PERM** — the no-model and no-information controls.

**The bar is set knowing the oracle reaches 0.0993515 (condition of ruling 01).** §2.3's in-sample oracle over the
nine round-4 arms is the floor of what the OLD information can do, so an arm that lands between 0.0993515 and the bar
has demonstrated nothing the oracle did not, and demonstrated it with new attributes rather than new weights.
Accordingly:

5. **J_T < 0.0993515**, strictly, in addition to criterion 1. An arm in [0.0993515, J*) is reported as a FAILURE of
   the round, not as progress, however it lands against the margin. This criterion cannot be met by reweighting and
   is the one that makes the round about information.

Criterion 4 replaces round 4's "below X-KNN", which passed by 0.083 % and carried no information. **A margin of under
0.5 % on any criterion is recorded as a failure of that criterion, not a pass**; round 4's experience is that a
0.08 % edge is indistinguishable from refit noise (the X-ABL check measured 7-DADMax refit noise at RMS 0.0046 °C,
row `297f3ed84691`).

**Single-look discipline, unchanged.** Claim → seal → score once. No test read of any kind. The England T-E block and
the U-1 cell stay unread under this file; U-1's keys-only lock (`f2195f5a0fc6`, `label_values_read: false`) is not
opened, and nothing here is a post-hoc change to a round-4 rule.

**Determinism.** The X-ABL finding stands: LightGBM is not bit-deterministic on weighted grab rows, so any G1c-path
refit is expected to miss 1e-3 °C on 7-DADMax. Round-5 refits are reported with that tolerance disclosed in the gate
record, as in round 4; frozen recipes are not switched to deterministic mode without a ruling.

---

## 6. Compute budget

Anchored on measured round-3 and round-4 timings, not estimates:

- EA-LSTM arm, per fold at seed 0, from `round3/loro/c1_B/*/s0/train_info.json`: **4.56, 5.87, 7.05, 8.38, 16.61 and
  4.66 GPU-min** = **47.14 GPU-min = 0.786 GPU-h for all six folds** (denominator: 6 of 6 folds present);
- boosted-tree arm fit, CPU, 4 threads: **20–32 min per fold-seed**, some R1/R4 folds 40–70 min (R4-D16);
- air2stream per-fold calibration: **≈16 GPU-min** (R4-D11, R4-D14);
- pool load: **327 s** measured in D1 today, per process.

| Item | Jobs | Budget |
|---|---|---|
| D2 confound controls (§2.6) | 1 | **already spent: ≈ 0.2 GPU-h** |
| D2-S England schema check (column names and null counts only) | 1 | minutes, CPU |
| D3 expanded-static build and US attribute screen | 1 | **already spent: ≈ 0.1 GPU-h** |
| **Reproduction gates** (`--config base40`, one per fold) | 6 | ≈ 3 CPU-h; a precondition, not a result |
| R5-S arm, `expanded_subset` (primary), seed 0 | 6 | ≈ 18 CPU-h |
| R5-S arm, `expanded` (sensitivity), seed 0 | 6 | ≈ 18 CPU-h |
| **X-KNN-S** — a FITTED arm (§2.10 correction), ≈ 3.0 CPU-h per fold | 6 | **≈ 18 CPU-h**, up from the ≈ 1 CPU-h this file first assumed when it mistook X-KNN for a lookup |
| R5-S-PERM control, seed 0 | 6 | ≈ 18 CPU-h |
| Comparator refits on expanded statics, seed 0: G1c, G1c-Ta, G2c (CPU) | 18 | ≈ 9–20 CPU-h |
| Comparator refits, C1-B and free_head_B (GPU, EA-LSTM) | 12 | **≈ 1.6 GPU-h** |
| Pc / Pc-Q recalibration on expanded donor selection (GPU) | 12 | **≈ 3.2 GPU-h** |
| R5-C residual decorrelation (CPU) | 6 | ≈ 3–7 CPU-h |
| **Screen total (what this file asks for)** | | **≈ 5 GPU-h and ≈ 95–130 CPU-h** |
| Seeds 1–2 for whatever passes G-T, matched-seed comparators | ≈ 36 | ≈ 12 GPU-h, requested separately **after** G-T |

**The screen is ≈ 5 GPU-h, well under the 18 GPU-h threshold that requires a separate approval,** and an order of
magnitude below round 4's cancelled R-SDc (≈ 50 GPU-h). The CPU figure roughly trebled against this file's first
revision, for a reason worth stating: §2.10 established that X-KNN-S and the arm itself are **fitted** LightGBM runs
at about 3 CPU-hours per fold, not the cheap lookups the first revision assumed. The parity refits are the bulk of
the remainder and they are not optional: without them the comparison is unfair. Nothing beyond the screen is
requested in this file.

**Mechanically, the arm needs no new modelling code at all.** `r3.schema_gbm.schema_featureset` builds its static
block from *every* column it is handed, so R5-S is the frozen `g1c` variant given a pool whose `.static` carries the
expanded columns. **No frozen or pinned file is modified**, which is also why the arm can be gated against round-3
G1c: it is the same recipe.

**On the CPU range.** The boosted-tree figures are quoted as ranges because round 4 measured 20–32 min for most
fold-seeds and 40–70 min for R1 and R4 (R4-D16), and the expanded static matrix will make each fit somewhat slower.
The range is the honest envelope, not a point estimate.

**Rules on every job:** through `sentinel.core.gpu` only; **never GPU 2**; segments of ≤ 2 h, chunked and resumable;
`nice 10` and 4 threads; launched only through the load-gated lane runner; at least 65 GB free; large outputs to
`/shared/data03/bcheng`; each fold given to exactly one lane so lanes cannot collide.

---

## 7. What test it would earn

Nothing in this file earns a test look. If and only if a round-5 arm passes G-T on all four criteria does M6 return to
the lead with a Stage-K request (seeds 1–2, matched-seed comparators) and, separately, the U-1 pre-England screening
veto, which stays locked and unread until then. The England T-E block stays unseen. No label text is drafted here.

---

## 8. Records

| Item | Location |
|---|---|
| This draft | `docs/preregistration/hydromet_round5_amendment_draft.md`, 0664, sha256 stated in the covering message |
| D1 script | `scripts/eval/hydromet_r5_headroom.py` (pre-pin; to be pinned in round-5 code-pin entry v1 before any fit) |
| D1 record | `$RUNS/hydromet/round5/diag/r5_headroom.json`, sha256 `821d2aa5873ca1ce3736f9f4f351ac77595598ffeae4a2ab24fa5fd2bc9a72f5` |
| D1 log | `$RUNS/hydromet/round5/logs/r5_headroom.log` |
| D2 script | `scripts/eval/hydromet_r5_confounds.py` (pre-pin) |
| D2 record | `$RUNS/hydromet/round5/diag/r5_confounds.json`, sha256 in §2.6 |
| D2 log | `$RUNS/hydromet/round5/logs/r5_confounds.log` |
| D3 script | `scripts/eval/hydromet_r5_attr_screen.py` (pre-pin) |
| D3 record | `$RUNS/hydromet/round5/diag/r5_attr_screen.json`, sha256 `55b8854e4d67b3dfb322b94e76977e4db6fd8ffe8cd9faa6dec387213910cbe5` |
| D3 log | `$RUNS/hydromet/round5/logs/r5_attr_screen.log` |
| Round-4 closing record | `docs/preregistration/hydromet_round4_closing_record_20261215.md` |
| Round-4 diagnosis record | `$RUNS/hydromet/round4/diag/diag_k2.json`, sha256 `1884350b…031a` |
| Code-pin entry v1 | `docs/preregistration/hydromet_round5_code_pins_v1.json`, 0444, sha256 `3c8e7acda4e9bed2753e8abd2359bbaea6ac7ac4a2bcffdd5aa76693a4b24b3d`, row `2f249124e0f6`, 91 files |
| Code-pin entry v2 | `docs/preregistration/hydromet_round5_code_pins_v2.json`, 0444, sha256 `2622468f2fe4c73831ed503fa26784aeb0f0682d09ad5ad95ff2dfa92ed2e3b2`, row `ee2d480a4160`, 92 files (adds the D4 control script) |
| England schema lock | `docs/preregistration/hydromet_round5_ea_schema_lock.json`, 0444, sha256 `fe9ff15a65bd4ce9f5a9915d2837aa81d9500bd437a2ac87fa31d14ae492fdde`, row `036e8c2c29ed` |
| England schema reader | `scripts/data/hydromet_r5_ea_schema_lock.py` (pinned in v1 before it ran) |
| Lead ruling 01 | `docs/preregistration/hydromet_round5_lead_ruling_01_20261215.md`, row `3c3be2d39ad5` |
| Deviations entry 01 | `docs/preregistration/hydromet_round5_deviations_01.md` (D-1 freeze-glob breach, remediated; D-2 the enumeration ruling; D-3 wrong env and the TabPFN correction) |
| Freeze-glob checker / verifier | `sentinel/hydromet_sota/r5/freeze_globs.py`, `sentinel/hydromet_sota/r5/freeze_verify.py` |
| Guard tests | `tests/test_hydromet_r5_freeze_isolation.py` (12), `tests/test_hydromet_r5_freeze_verify.py` (8), `tests/test_no_tabpfn_repo_wide.py` (7) |
| R5-S arm | `scripts/eval/hydromet_r5/r5s_arm.py`, gated on reproducing round-3 G1c |
| Code-pin entries v3–v6 | rows `b43f27b3173f`, `e372cdbc9cfe`, `a5f2d4d094d6`, `6621b0bed3b4` |
| D4 control script | `scripts/eval/hydromet_r5_d4_controls.py` (pinned in v2) |
| D4 record | `$RUNS/hydromet/round5/diag/r5_d4_controls.json`, sha256 `ab7dc0e2be2f54507f1af51771020df7b22404bbbd0460636c1c048dfc5e8534` |

**GPU use under this file, all through `sentinel.core.gpu.acquire_gpu`, GPU 2 never requested:**

| Job | Card | Lock taken | Wall |
|---|---|---|---|
| D1 `m6_r5_headroom` | **GPU 9** | 2026-12-15 16:16 EST | 381 s |
| D2 `m6_r5_confounds` | **GPU 8** | 2026-12-15 16:27:13 EST | 407 s |
| D3 `m6_r5_attr_screen` | **GPU 9** | 2026-12-15, after D1 released it | 349 s |
| D4 `m6_r5_d4_controls` | **GPU 9** | 2026-12-15, under pin v2 | 364 s |

A first D3 attempt failed in `torch.linalg.solve` with `CUSOLVER_STATUS_NOT_INITIALIZED` while eight of the nine
permitted cards were loaded by other workstreams. It wrote no record and no row. The ridge systems are at most
85 x 85, so they were moved to a CPU float64 solve and the GPU kept for the distance work; the penalty selection was
at the same time moved off the training residual and onto a held-out 20 % of each fold's fit sites.

## 9. Not released by this file

No England data path, no T-E label, no U-1 label value, no test-role site, no FREEZE, no stamp, no registry row for
any round-5 arm, and no claim. D1 registers nothing: round 5 has no code-pin entry yet, so its record is explicitly
pre-pin development evidence and is cited by sha256 only.
