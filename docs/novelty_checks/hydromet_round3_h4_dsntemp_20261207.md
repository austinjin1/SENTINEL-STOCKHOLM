# H4 note: can δSNTEMP (Rahmani et al. 2023) run on M6's round-3 inputs?

**Date:** 2026-12-07. **Written by** the M6 workstream agent (AI-assisted).

**Authority:** lead ruling H4, `docs/preregistration/hydromet_round3_lead_rulings.md` (stamp row `db6424d853f4`). Before gate K2, assess whether δSNTEMP's code can run on our inputs within 1 day and 6 GPU-h. If it can, it joins the temperature cells as an applicable baseline. If it cannot, a dated note says why.

**Verdict: it cannot run on our inputs as released.** The reason is a hard one, not cost: **the released model takes observed daily discharge at the prediction site as an input**. M6's input contract forbids that at the unmonitored reaches the round-3 cells score (no in-situ input of any kind; amendment §2.3). It is therefore **not** added as a baseline under H4.

Unchanged by this note:
- The novelty-check wording and the route file: δSNTEMP stays the named closest prior art (H4, last bullet).
- Every first-in-class sentence names δSNTEMP as the closest prior art and states the two differences:
  - a cross-country zero-shot evaluation (US → England, gridMET → ERA5-Land);
  - learned air2stream thermal-inertia parameters, whereas δSNTEMP's network estimates source fractions inside a PRMS/SNTEMP core.

## What was opened (2026-12-07, by me)

- **USGS data release** "Identifying structural priors in a hybrid differentiable model for stream water temperature modeling at 415 U.S. basin outlets, 2010-2016", doi:10.5066/P9UDDHVD (CC0). Opened through the ScienceBase JSON API (item `64888368d34ef77fcafe3936`), because the HTML pages refused automated fetches.
  - Child items: "1. Model code" (`code.zip`, 82,951 B; `code_readme.md`; `code_file_dictionary.csv`), "2. Inputs" (`02_inputs.xml`, `forcing.feather`, `attr_415_tmean_ccov.feather`, `x.npy`, ...), "3. Simulations" and "4. Figure code".
- `code.zip` was downloaded to a quarantine directory and **read as text only, never executed**.

**Evidence that observed discharge is an input:**
- `config/config_SNTEMP_only.yaml` line 18: `varT_NN: ['dayl(s)', 'prcp(mm/day)', 'tmax(C)', 'tmin(C)', 'vp(Pa)', 'srad(W/m2)', '00060_Mean']`. These are the LSTM's dynamic inputs.
- The same file, lines 32–34: `varT_SNTEMP` includes `'00060_Mean'`. These are the process core's dynamic inputs.
- `MODELS/PGML_STemp.py` line 1224: `obsQ = x[:, :, vars.index("00060_Mean")]... * 0.028316` (cfs to cms). Observed discharge enters the heat-balance core.
- `02_inputs.xml`: `00060_Mean` is defined as "average daily discharge from https://waterdata.usgs.gov/nwis".

**Other inputs** (from `02_inputs.xml`):
- Daymet forcing (`dayl`, `prcp`, `tmax`, `tmin`, `vp`, `srad`);
- `ccov` derived from it;
- GAGES-II-type basin attributes (for example `PERDUN`, `PERHOR`, `BFI_AVE`).

These are US-only products. The round-3 schema uses gridMET or ERA5-Land and 40 RiverATLAS attributes.

**Runtime environment:** a dedicated conda environment (`environment_PGML_Linux.yml`; CUDA 11.4 era). It was not installed, because nothing is ever installed into `sentinel2`.

## Why "on our inputs" is not achievable within the H4 budget

1. **Observed discharge.**
   - At England test stations there is no co-located observed discharge in M6's inputs, and the contract bars it.
   - The only contract-compliant substitute is M6's forcing-only discharge estimate Q̂ (`QStack`, clean stop).
   - Swapping observed Q for Q̂ changes the information the model receives, so the result would not be "its code on our inputs". It would be a re-implementation with a material deviation.
2. **Attributes and forcing.** GAGES-II attributes and Daymet would have to be replaced by RiverATLAS and gridMET or ERA5-Land. That adds a second and third deviation.
3. **Cost of what would be needed.** A faithful D3-style re-implementation, "re-implemented after Rahmani et al. 2023", would require:
   - every deviation listed;
   - an independent review before the first fit (part 2, D3).

   It would plausibly fit about 1 day of engineering and 2–4 GPU-h. But it is a **re-implemented, modified** model, not the published code, and H4 asks about the code.

## Offered to the lead (no action taken)

If the lead wants δSNTEMP represented anyway, the only compliant option is a D3 re-implementation with Q̂ in place of observed discharge. It would be named "re-implemented after Rahmani et al. (2023), forcing-only discharge, RiverATLAS attributes", with all three deviations listed and reviewed before its first fit.

It would join the temperature cells as an **applicable baseline**. It would never be a mandatory published comparator: under the route file, those cells have none.

**This needs a lead ruling before K2.** Without one, the temperature cells proceed as stamped.
