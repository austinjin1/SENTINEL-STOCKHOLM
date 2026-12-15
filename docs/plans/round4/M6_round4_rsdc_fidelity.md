# M6 round 4: can R-SDc (Siddik et al. 2026) be specified faithfully? Working note, no fit

**Written** 2026-12-14 by the M6 workstream agent (AI-assisted), on the lead's instruction to work this out before the
review. **Nothing is fitted** until the review passes and the lead stamps the plan.

**Source:** Siddik, Turner, Gomez-Velez, Tanim, Kao (2026), *J. Hydrol.* 666:134780, doi:10.1016/j.jhydrol.2025.134780.
- I read the full text (OSTI PDF, as text) on 2026-12-14; it was fetched by the M6 literature helper.
- Section and line references below are to that text, §2.2–2.3.

## What the paper specifies (as read)

| Item | Paper | Specified? |
|---|---|---|
| Architecture | "two stacked LSTM layers with 64 hidden units each"; statics "concatenated with the LSTM's latent representation (following Kratzert et al., 2019)"; "single neuron with linear activation" | Yes |
| Sequence | "sliding window of 365 consecutive days … to predict stream temperature on day 365" | Yes |
| Regularisation | "dropout regularization (dropout rate = 0.5) between the LSTM layers and before the output layer" | Yes |
| Optimiser | Adam, "initial learning rate of 0.0001", "batch size = 48", MSE loss | Yes |
| Schedule | "Training proceeded for 100 epochs"; "The model state from the final training epoch (epoch 100) was saved for evaluation"; about 20 % of training basins held for internal validation (monitoring only; no early stopping is stated) | Yes, but "epoch" is not defined in samples per epoch (see gaps) |
| Dynamic inputs | Daymet-type reanalysis (Kao et al. 2024): tmax, tmin, precipitation, shortwave radiation, vapour pressure, SWE; simulated streamflow (Ghimire et al. 2023); averaged over the basin or the thermal-integration subbasin | Yes |
| Static inputs | StreamCat, whole upstream catchment: BFI, elevation, imperviousness, % urban, barren, ice/snow, forest, open water, watershed area, precipitation and temperature means and SDs, mean SWE; plus long-term climate means (Table 1) | Mostly (Table 1 is partly garbled in the text extraction) |
| Normalisation | Not stated in the text read | **No** |
| Seeds and ensembles | "random seed" fixed; no ensemble stated | Single model |
| Code | "https://code.ornl.gov/RiTHyMs/" (GitLab) and the Hydrosource data release | **Not reachable today** (HTTP 503 at 2026-12-14). Retry before the fit |

## What our schema forces, and how each item would be stated as a deviation

1. **Forcing:** site-cell gridMET (US) / ERA5-Land (England), the 11 schema channels, in place of basin- or
   subbasin-averaged Daymet.
   - The paper's thermal-integration subbasin cannot be built for England from the pinned inputs.
   - vp is derivable from `sph_kgkg` and pressure; that derivation would be stated.
2. **SWE:** not in the schema (gridMET has none). It is dropped and stated. The paper reports SWE "produced minimal
   degradation" when permuted (§3.3), so the expected effect is small but not zero.
3. **Streamflow:** the fold's clean-stop Q̂ (`QStack(stop_on="fit_holdout")`, round-3 Pc-Q input) in place of
   Dayflow simulated streamflow. Both are modelled discharge, and neither is observed.
4. **Statics:** the 40 RiverATLAS schema statics in place of StreamCat.
   - RiverATLAS has no BFI.
   - `gwt_cm_cav`, `kar_pc_use` and `lka_pc_use` are the nearest groundwater and storage proxies.
5. **Epoch definition and normalisation:** to be taken from the code repository if it becomes reachable.
   - If not, the round-3 R-TDc conventions are used (standardise on the fold's training pool), stated as such.
   - **Corrected (re-check F-2; the plan §4 (f) governs).** The step count is the **paper's**, not one computed from
     our pool:
     - 216 fitted basins (270 less about 20 % internal validation) × 2,192 days (2011–2016) = 473,472 windows per
       epoch;
     - ⌈473,472 / 48⌉ = 9,864 steps per epoch;
     - 100 epochs = **986,400 gradient steps at batch 48**, per fold and seed.

     This is a full-coverage upper bound, and an actual count from the ORNL code or data replaces it, stated before
     the fit. The earlier wording ("computed from our pool") was wrong: it would have given 10× more steps or more.
6. **Training data:** our LORO-dev pool and folds, with no 2011–2016 / 2017–2019 time split (the LORO cell scores the
   train block of held-out regions).

## Assessment

- The **network, optimiser, sequence, dropout and schedule are specified exactly**, so the recipe can be re-run.
- The **inputs cannot be the paper's** (items 1–4). That is the same situation as R-TDc and is inherent in the common
  schema the England transfer needs.
- Fair wording: "R-SDc: Siddik et al. 2026 LSTM recipe re-run in the common schema (deviations 1–6)".
- **Cost:** a 2 × 64 LSTM over 365-day windows is light.
  - 100 epochs at batch 48 over our pool (thousands of locations, about 14 water years) may be many steps.
  - It is estimated from a timing smoke run before the fit, and chunked into resumable ≤ 2 h GPU jobs.
  - If it exceeds about 6 GPU-h for six folds, the lead decides before it runs.
- **Open before the fit:**
  - retry the GitLab code;
  - fix normalisation and the epoch definition from it;
  - write the deviation list into the round-4 amendment.
