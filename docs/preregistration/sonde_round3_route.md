# SENTINEL-Sonde (M1): round-3 route file (rule FIC). One route per labelled cell, fixed at the stamp

**Status:** DRAFT v0.1, 2026-12-07, written by the M1 workstream (AI-assisted). It is to be stamped **together with**
`docs/preregistration/sonde_round3_amendment.md` (sha256
`dc87b5dbe42bad0c027978f8342660bbaa849879ad6d7e96ba6f6ecd6e6ef6ed`), **which it does not edit**.

**Implements** `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part2.md`: §C4 (user directive), §FIC 1–5, §D1, §D3
and §G1.

**Written before any validation number exists** on any cell named here (amendment §0).

**Novelty check:** `docs/novelty_checks/sonde_round3_20261207.md`, sha256 in §6.

## 0. Cells (D1: a cell is a target × track)

| Cell | Labelled? | Basis |
|---|---|---|
| **M1-H3 / hourly-IV DO** | Labelled if its exact pre-freeze HUC4 count G ≥ 53 (A3, amendment §2.6); otherwise descriptive | Planning count 50, metadata projection 60 |
| **M1-H3 / hourly-IV water temperature** | Labelled (G ≥ 34; planning count 73) | A3, amendment §2.6 |
| **M1-H3 / hourly-IV specific conductance** | Labelled (G ≥ 36; planning count 66) | A3, amendment §2.6 |
| M1-N / DV variables (T, DO mean and min, SC, turbidity, NO3) | **Descriptive only**, scored in the single joint look | G1 RQ-4 (cannot be powered: 16–24 HUC4) |
| M1-H3 secondary targets: hourly turbidity, IV-defined daily statistics, hypoxia hours, EW-H1h | Descriptive | Amendment §2.1; R5 |

- S1b and S-T are sensitivities of the labelled cells, not cells.
- The E2-H arm (amendment §8) takes the route of the cell it is scored in, and is credited only through its margin over
  E2-H-B.

## 1. Route per labelled cell (FIC.1; fixed at the stamp, never changed afterwards, FIC.2)

<!-- ROUTE-TABLE-BEGIN -->
| Cell | Route | Basis in the novelty check | Published-method comparator |
|---|---|---|---|
| **Hourly-IV DO** | **First-in-class (§15.1)** | §3.1, §4: no published method for the exact task. The nearest, Cerqueira et al. 2024, is marine, ≤ 24 h, without NWP or an unseen-site test, and its code is not public. | None exists for the exact task. Kept anyway (bar only harder): R-NH-hourly, Hy2DL `MF2LSTM`, and **TFT after Padrón et al. 2025** (below). |
| **Hourly-IV specific conductance** | **First-in-class (§15.1)** | §3.3, §4: no published method for the exact task. The nearest, Karahan et al. 2026, covers 2 sites, ≤ 4 h, without NWP or an unseen-site test. | As for DO |
| **Hourly-IV water temperature** | **SOTA** | §3.2, §4. Padrón et al. 2025 (*HESS* 29:1685) publishes NWP-driven, multi-site, probabilistic (CRPS) stream-temperature forecasting, tested at new and ungauged stations, with public scripts. It is **daily** and 1–32 d, so not our exact hourly task. **Under FIC.2 the hourly framing must not escape it**, so the conservative route is SOTA. | **Mandatory: Padrón et al. 2025, TFT and LSTM encoder–decoder, re-run on our split.** Also R-NH-hourly, `MF2LSTM`, and the Zwart et al. 2023 LSTM + EnKF variant if its code is opened (amendment §4.6). |

**The Padrón et al. 2025 comparator** (added by this file to the amendment §2.7 reference set, for **all three
cells**; adding a reference only makes the bar harder):
- **Code.** Their scripts (doi:10.3929/ethz-b-000718530) **have not been opened yet** (novelty check §6). They are
  opened before the CV starts and recorded (path, version, licence).
- **If they cannot run on our inputs,** a faithful re-implementation counts under D3: the paper's architecture and
  training recipe, every deviation listed, an independent review before the first fit, and any claim naming it
  "re-implemented after Padrón et al. 2025".
- **Adaptation is limited to the data interface:**
  - hourly targets at our five leads;
  - the same hindcast inputs as every comparator, and the GEFSv12 forecasts as known-future inputs;
  - quantile outputs mapped to 19 levels;
  - tuning parity: 2 configurations.
- **Cost:** about 12 GPU-h (3 targets × 2 configurations × 3 folds + 3 final seeds). The amendment's S-4 cap of 170
  GPU-h is unchanged.
- **Installation:** any library it needs goes into `sentinel_nh`, never into `sentinel2`.

**Label wording, fixed now:**
- **DO and SC (first-in-class):** "First-in-class (§15.1) on M1-H3 hourly <DO | specific conductance>: the first
  weather-driven, multi-site probabilistic forecasts of hourly <variable> at unseen USGS stations (+6–72 h)[, from diel
  signatures], beating every applicable baseline, including a tuned GBM with the same diel features and GEFSv12
  forecasts, with CI excluding 0 (3 seeds, Holm)."
  - The bracketed phrase appears only if the §4 attribution rule holds.
- **Temperature (SOTA):** "SOTA on M1-H3 hourly water temperature (new USGS stations, GEFSv12 forecasts), against
  Padrón et al. 2025 (TFT, LSTM encoder–decoder) re-run on our split, and every other reference."
- **Otherwise:** "competitive" or "negative".

**Scooping:** the CIROH "NEXT" project (novelty check §3.2, §5) is ongoing work. FIC.2 fixes these routes at the stamp
whatever it later publishes. The write-up cites it.
<!-- ROUTE-TABLE-END -->

**What every route keeps (FIC.3).** The bar against baselines is unchanged: amendment §2.3, with the confirmatory rule
of §2.6. Every labelled cell must beat, with the lower 95 % bound > 0 at every lead and in each of 3 seeds (Holm),
**every** applicable reference of amendment §2.7. That includes:
- **GBM-hourly given the same inputs and the same new signal**: the diel features of amendment §4.1, the GEFSv12
  forecasts and the same hourly disaggregation (A4 parity);
- **E2-H-B**, whenever E2-H is the candidate;
- R-NH-hourly and Hy2DL `MF2LSTM`. These are published designs from streamflow forecasting, transferred here. Under the
  first-in-class route they are **kept** as comparators even though no published method exists for the exact task:
  keeping them can only make the bar harder.

## 2. The ecological signature each cell uses (FIC.4)

All three cells read the same object: **the station's own diel cycles over the last 14 days** (336 hourly IV values per
variable, with masks). They are read jointly with the co-located variables, and driven forward by **GEFSv12 forecasts
made hourly** by fixed solar-geometry and Tmax/Tmin templates (amendment §5.3). The cells differ in which part of that
signature carries the forecast:

| Cell | Signature | What it encodes (ecology / physics) |
|---|---|---|
| Hourly DO | The **diel oxygen cycle**: daytime photosynthetic rise, nocturnal respiratory decline, the pull of reaeration towards saturation. Read with co-located hourly temperature (solubility, respiration rate) and discharge or stage (reaeration, dilution). | Its amplitude tracks the reach's current gross primary production and respiration. Its nightly decline rate tracks respiration and reaeration. Its phase tracks the light regime. Forecast radiation and air temperature then set tomorrow's production and tonight's minimum. |
| Hourly water temperature | The **diel thermal cycle**: amplitude and phase, and their 14-day trend. Read with co-located discharge or stage. | Thermal inertia and exposure: depth, discharge, shading, groundwater buffering and the lag between air and water peaks. Forecast air temperature and radiation drive the next three days' cycle through that inertia. |
| Hourly SC | **Diel and event conductance dynamics**: diel evapoconcentration and biological cycles, dilution on rising discharge, road-salt and first-flush pulses. Read with co-located discharge or stage and temperature. | Source mixing (groundwater vs event water) and salt storage. Forecast precipitation and temperature (rain, melt) set the timing and size of the next dilution or flush. |

- **Prior use.** The novelty check (§6) records whether any published forecasting method has used these signatures for
  the task.
- **Parity.** The signal itself is not withheld from anyone (A4, FIC.3): GBM-hourly, LSTM-hourly, R-NH-hourly,
  `MF2LSTM` and Chronos-2 receive the same hourly history and the same forecasts.

## 3. Why a tuned GBM given the same inputs cannot exploit it (FIC.4)

GBM-hourly receives the same diel history as a fixed, a-priori feature set (amendment §4.1):
- the last value;
- the value at the target's hour on day d and day d − 1;
- the 24-h minimum, mean and maximum for two days;
- the diel amplitude;
- the 6-h slope;
- the hour × month anomaly;
- the daily forecast fields, degree-days and the disaggregated forcing at the target hour.

What a per-lead tree ensemble cannot do with those inputs:
1. **Recover the latent diel regime from the raw sequence.** It sees only the summaries chosen before training, not
   the 336-hour multivariate shape. It cannot learn a new summary: the shape of the night-time decline, the lag
   between the temperature and DO peaks, or a 14-day drift in amplitude. A sequence encoder learns such summaries from
   the data.
2. **Carry one state through the hourly forecast trajectory.**
   - Each lead is a separate regression on target-hour forcing and day-level aggregates.
   - So the effect of forcing at *earlier* forecast hours enters only through hand-made aggregates. Examples: afternoon
     radiation setting the next night's DO deficit; a rain pulse at +20 h diluting SC at +24 h; two hot afternoons
     stacking in a deep, slow reach.
   - SONDE-HX's hourly decoder integrates the forcing hour by hour from the hindcast state.
3. **Couple the variables' signatures in one state.** Temperature drives DO solubility and respiration; discharge
   drives SC dilution and reaeration. The GBM sees each coupling only through features listed separately for each
   target.

These are **claims to be tested, not assumptions:**
- the fold-1 stop rule S-1 (amendment §7) tests the weak form against GBM-hourly;
- the ablations of §4 attribute the gain.

## 4. Switch-off ablations (FIC.4)

All are defined in amendment §3.3 (1 seed, fold 1, counted as configurations).

| Ablation | What it switches off | Role |
|---|---|---|
| **A1: no hourly hindcast** | The **diel signature itself**: the 14-day hourly cycles are removed and only daily states remain | **The FIC switch-off for all three cells** |
| A2: no hourly decoder | The hour-by-hour coupling of the signature to the forecast forcing (claim 3.2) | Secondary switch-off; also the novelty test of S-2 |
| A3: single-task | The cross-variable coupling (claim 3.3); matters most for DO | Secondary |
| A4: no NWP | The forcing that drives the signature forward | Information check |

**Signature-attribution rule** (added here; it changes no test, and no bar is lowered):
- **Wording "from diel signatures".** A label, if earned under amendment §2.3, carries this wording only when the
  selected configuration's fold-1 out-of-fold mean (over leads) median per-site CRPS skill against diel persistence
  exceeds A1's by **> 0.002** on that cell.
- **Otherwise** the label (if earned) is worded without attributing the gain to the diel signature, and A1's result is
  reported beside it.

## 5. Interpretation of G1 RQ-1 recorded for the stamp

- "Training on WY2008–2023 for SONDE-HX" is read as: **for the M1-H3 track, every model in it**. A4 parity requires the
  same rows for every comparator.
- It is not read as: for the SONDE-HX network alone.
- It does not apply to M1-N or to the closed daily line.
- No reserved, test-role or 2023-10-01+ row is used.
- **If the lead meant otherwise, the lead corrects this line at the stamp.**

## 6. Novelty check and hashes

<!-- NOVELTY-REF-BEGIN -->
| File | sha256 |
|---|---|
| `docs/novelty_checks/sonde_round3_20261207.md` (FIC.5 form; 23 queries on 2026-12-07; exact opened URLs in its §6) | `e89797a76282ac75b6caa39d638573c83baf0225cc341ff29b73bff894ff8e80` |
| `docs/preregistration/sonde_round3_amendment.md` (not edited by this file) | `dc87b5dbe42bad0c027978f8342660bbaa849879ad6d7e96ba6f6ecd6e6ef6ed` |
| `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part2.md` (0444) | see the lead's stamp row |

**One correction the novelty check makes to the M1 plan** (`docs/plans/round3/M1_round3_plan.md` §4.4(a), phase 1),
recorded here because the plan is not edited:
- An NWP-driven encoder–decoder water-quality forecaster **does** exist at daily resolution (Padrón et al. 2025).
- So SONDE-HX's novelty is: the hourly decoder, the multi-resolution hindcast, the diel-signature inputs and the
  multi-variable coupling.
- It is **not** "the first hindcast→forecast water-quality model".
<!-- NOVELTY-REF-END -->

## 7. Deviations log

| Date | Change | Reason |
|---|---|---|
| 2026-12-07 | v0.1 written before any validation number on any cell | lead rulings part 2, FIC and G1 |
