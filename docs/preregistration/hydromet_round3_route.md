# SENTINEL-Hydro (M6, `hydromet`): round-3 routes per labelled cell (rule FIC)

**Written** 2026-12-07 by the M6 workstream agent (AI-assisted).

**Status: draft.** The lead stamps it together with the round-3 amendment.

**Authority:**
- `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part2.md` (sha256 `33054bba…6545`): rules C4, FIC.1–5, D1 and G5.
- Part 1, `LEAD_RULINGS_ROUND3_20261207.md` (`d27480bd…`).

**Companion files:**
- The round-3 amendment, `docs/preregistration/hydromet_round3_amendment.md`, sha256 `bb8859c406b0a5134f44de02b79bcf7acdf84689567f6e471fa181841b5bfc26`. It is **not edited**.
- The dated novelty check, `docs/novelty_checks/hydromet_round3_20261207.md`.

**What this file adds.** The amendment fixes the arms, cells, estimands, comparators, gates and label conditions. This file only adds the **route** of each labelled cell, and the label wording that follows from it. Where the two files differ on route or label wording, this file governs. On everything else, the amendment governs.

---

## 1. Rules that bind every route (FIC)

- **Fixed at the stamp.** The route of each cell is fixed at the stamp. It **never changes** after any validation number on the track exists (FIC.2). A cell is never redefined to escape a strong baseline (§15.5 item 3).
- **The baseline bar stays (FIC.3).** A first-in-class route removes only the *mandatory published-method* comparator, and only where none exists. Every other condition of amendment §7 still applies:
  - beat every applicable baseline with a CI excluding 0, including:
    - the tuned GBMs given the same inputs and the same new signal (G1c, G2c and G1c-Ta);
    - the same physics core with kNN regionalisation (Pc and Pc-Q);
    - the matched ensemble control, whenever an ensemble is credited;
  - Holm;
  - every seed;
  - the natural estimand with the same sign;
  - the minimum-groups floors;
  - the cell's MDE at or below its committed effect (A3, applied per cell as in D1).
- **R-TDc stays.** The top-down LSTM class re-run on our data is **kept as an applicable baseline** in every temperature cell. The route does not remove it (the stricter reading).
- **Label wording follows the route.**
  - First-in-class: "first-in-class on England zero-shot daily water temperature (mean)".
  - SOTA: "SOTA on England zero-shot daily dissolved oxygen (mean)".
  - A label is scoped to its cell and never generalised.

## 2. Routes per cell

**Claim model:** C1 δ-A2S-T (selected configuration); C2 only under amendment §5.2. Family: England zero-shot, Holm-6 (amendment §7).

### Temperature cells: first-in-class route

| Cell | Route | Basis |
|---|---|---|
| `temp_c_mean`, KGE (balanced primary, natural beside it) | **FIRST-IN-CLASS** | Novelty check §4 (A) and (B): no published method evaluated on cross-country zero-shot daily water temperature, and no learned thermal-inertia parameterisation |
| Heat-wave RMSE of `temp_c_mean` (forcing-defined windows) | **FIRST-IN-CLASS** | As above. No published evaluation of heat-wave-window error under cross-country zero-shot was found |
| Heat-wave RMSE of `temp_c_7dadm` | **FIRST-IN-CLASS** | As above |

- **Ecological signature:** **learned thermal inertia.** This is the reach's damped, lagged relaxation of water temperature toward air temperature. The parameters are a2 (air coupling), a3 (relaxation rate), a1, a5 and a6 (offset and seasonal heat), and in configuration B a4 (flow-modulated inertia, θ^a4). They are learned end to end from catchment attributes across all US training reaches, and they encode how a reach buffers atmospheric heat (groundwater, depth and volume, shading).
  - In the heat-wave cells, the signature acts through damping and lag during multi-day heat.
  - Neither use was found in published work (novelty check §3 #1–#4).
- **Mandatory published comparator:** none for the exact task (FIC.1 and FIC.3). R-TDc is kept as an applicable baseline.
- **Applicable baselines:** G1c, G2c, G1c-Ta, Pc, Pc-Q and R-TDc in both forms; plus C2's X8 control if C2 is credited.

**Why a tuned GBM given the same inputs cannot exploit it.** G1c-Ta receives exactly the air-temperature information and statics that C1 uses; G1c and G2c receive more.
1. A GBM is a static map from a feature vector at day *t* to an output. Its memory is the fixed set of hand-built causal windows. It has no latent water-temperature *state*, so it cannot force its response to a new air-temperature trajectory to be a bounded relaxation with a reach-specific timescale.
2. It shares information across reaches through partitions of feature space, not through one low-dimensional *physical* parameter vector per reach learned jointly for all reaches.
3. Under zero-shot shift (England's attributes, the ERA5-Land product), its outputs are sums of leaf values learned on US rows. C1's output is ERA5-Land air temperature propagated through physically bounded dynamics.

The signature therefore acts exactly where training data do not cover the test domain. **Honest caveat:** this is inductive bias, not extra information. That is why the ablations below are required.

**Switch-off ablations** (all in amendment §5.1):
- **(i) Free head:** the integrator is replaced by a GRU, with the same inputs, encoder, heads, loss and data. This removes the physics.
- **(ii) Pc:** the same core, with per-site calibration and kNN donors instead of learned regionalisation. This removes the *learned* thermal-inertia map.
- **(iii) G1c-Ta:** the same information in a tuned GBM. This removes the model class.

**What the route requires.** C1 must beat all three ablations. If it beats only the GBMs but not (i) or (ii), the gain is not the signature, and no first-in-class label is given.

### DO cells: SOTA route

| Cell | Route | Basis |
|---|---|---|
| `do_mgl_mean`, KGE | **SOTA** | A published method exists for daily river DO at stations whose DO was withheld, with our input family: Tan, Yi, Ma & Shan 2026, *Water* 18:2757 [F] (novelty check §3 #8) |
| `do_mgl_min`, KGE | **SOTA** | As above |

- **Ecological signature:** **none new is claimed.** The DO head is DO saturation at C1's water temperature, times a monthly ratio.
- **Mandatory published comparator: R-DOT** (Tan 2026, re-run on our split from its code, opened before its fit). If it cannot be re-run within 3 GPU-h, these cells become **descriptive** (amendment §6). D3's re-implementation option is not invoked; the amendment's stricter rule stands.
- **Applicable baselines:** G1c, G2c, Pc-DO and R-TDc.
- **Why a tuned GBM given the same inputs cannot exploit it, and the switch-off ablation:** not applicable. There is no new signature, so these cells can be labelled only by beating R-DOT and every baseline outright.

### Descriptive cell: no route

| Cell | Status |
|---|---|
| `temp_c_7dadm`, KGE | **Descriptive** under A3. Its MDE at icc 1.0 (0.022 balanced, Holm-6) is above its committed effect (0.014; amendment §3.4) |

**Fine-tuned family.** It runs only on the lead's written go after gate K3. The routes are fixed **now**, by cell and identically:
- temperature and heat-wave cells: first-in-class;
- DO cells: SOTA;
- `temp_c_7dadm`: descriptive.

The basis for the temperature cells is the novelty check's verdict (B) on the method. The only national England model found is monthly and daytime-only (novelty check §3 #6 [F]); no daily England-wide model for unmonitored reaches was found.

## 3. ERA5-Land everywhere: a secondary arm, not a cell

- **Default forcing:** stays as stamped (gridMET for the US, ERA5-Land for England).
- **When it starts.** Once the user's Copernicus key exists (in `~/.cdsapirc`; read only by the `cdsapi` library, never by an agent), "ERA5-Land everywhere" becomes a **secondary arm**:
  - US training sites are re-forced from the CDS ERA5-Land point time series;
  - the pull is stream-aggregate-delete, ≤ 2 GB transient, inside M6's 20 GB cap, run after `df` and checked against the 60 GB floor.
- **Status of its numbers:**
  - its results are reported descriptively beside the claim model's;
  - it is **never a labelled cell and never the claim model**.
- **Before any England number,** its configuration needs a stamped entry. It is counted in the caps.

## 4. What this file does not change

- The amendment's arms, gates (K1–K4, K2-C2), comparators, estimands, committed effects, caps and order of work.
- C3 stays deferred.
- No validation number is computed on a new arm before the lead stamps the amendment and this file.
