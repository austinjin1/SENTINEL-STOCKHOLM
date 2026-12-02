# Addendum 01 to the discharge-as-input design specification

Written by the campaign lead, 2026-11-13 22:58 EST (time from `date` in the same command). The specification
(`LEAD_DESIGN_discharge_input_20261113.md`, sha256
`c920c1b92f95285dab37bf542a364b4fadb1979f5603d3f183d4ff80dbc270e2`) is **0444 and is not edited**; this addendum
stands beside it, as every correction in this campaign has. **It changes the step order and collapses the cost,
for one reason: after writing the specification the lead read the code, and the deployable pathway is already
built.**


## 1. What is already in the repository

Asserted against the source by the generator of this file, which refuses to write if any of it is absent:


(a) **`Air2StreamQ` exists and is implemented** — `sentinel/hydromet_sota/physics.py`, `class
Air2StreamQ(Air2StreamRegional)`, `name = "air2stream_q_regional"`, with its own integrator
`air2stream_q_simulate`. Its docstring: *"``air2stream_regional`` with the θ^a4 flow scaling driven by the stacked
discharge prediction Q̂."* This is the flow-scaled thermal physics the diagnostic points at.

(b) **The discharge GBM that produces Q̂ exists** — `sentinel/hydromet_sota/gbm.py`: `qhat_features`, `QHAT_NAMES
= ("f_qhat_log", "f_qhat_log_m7", "f_qhat_log_m30")`, and `append_qhat`.

(c) **Q̂ is already computed and on disk for three seeds** — `sota_gbm_C2a_s0/qhat.npy`,
`sota_gbm_C2a_s1/qhat.npy`, `sota_gbm_C2a_s2/qhat.npy` under `$RUNS/hydromet/sota/`, sizes 40,019,840 B,
40,019,840 B, 40,019,840 B.

(d) **The scoring path already knows about it** — `scripts/eval/sota_hydromet_score.py` wires an `own_physics_q`
comparator for `air2stream_q_regional_ws` and `dosat_ratio[air2stream_q_regional]_ws`; and
`scripts/eval/sota_hydromet_trackn.py` already calls `set_qhat` on any member that has it.


(e) **And it has never been evaluated.** Over 88,843 registry rows with superseded rows dropped, **zero** rows
name any `air2stream_q` variant. The air2stream models that do have rows are: `hydromet_air2stream_regional`,
`hydromet_air2stream_regional_nogauge`, `hydromet_air2stream_regional_ws`,
`hydromet_dosat_ratio[air2stream_regional]`, `hydromet_dosat_ratio[air2stream_regional]_nogauge`,
`hydromet_dosat_ratio[air2stream_regional]_ws` — every one of them the *unscaled* regional member or its DO ratio.


## 2. Why this reverses the step order

The specification put the **oracle** (observed discharge) first, on the reasoning that it bounds the available
headroom cheaply, with the deployable step second. That ordering was right given what the lead believed about the
codebase and is wrong given what is in it.


**Q̂ is forcings-derived by construction.** `gbm.py` says so in the source: the Q̂ features enter *"as dynamic
inputs … (a model output from forcings, not an in-situ input)"*. So the flow-scaled member needs **no gauge at the
prediction reach** and is **claim-eligible by construction** — it does not carry the defect that made the oracle
arm undeployable. Meanwhile `data.py` still records the bound the diagnostic relied on, in the same words: the
discharge auxiliary target is *"never an input"*.


**Revised order, and it is strictly better:**


**Step 1 (now first) — the DEPLOYABLE flow-scaled members.** `air2stream_q_regional_ws` and
`dosat_ratio[air2stream_q_regional]_ws`, on the inner split, with the existing Q̂. No new architecture, no new
training of the thermal member (the physics members are *calibrated*, not fitted by gradient descent), and Q̂
already computed. The first number this produces is already claim-eligible. If it clears the bar, we have a claim
path without an undeployable detour.


**Step 2 (now contingent) — the ORACLE, run only if step 1 fails.** Its purpose changes from "measure the
headroom" to **"separate two different failures"**: if the deployable member does not help, the oracle tells us
whether discharge itself carries no information for this residual, or whether our Q̂ is simply too poor a
reconstruction of it. Those have opposite consequences — the first closes the lever, the second points at the
discharge model — and without the oracle they are indistinguishable. Every condition the specification placed on
the oracle still binds, above all that it is barred from being a claim.


## 3. What this does to the cost, and what it does not change

The specification projected ~1.0 GPU-h with a 2.5 GPU-h bound for a three-seed neural arm. **Step 1 as revised
needs no GPU at all in the ordinary case**: it calibrates a physics member and scores it. M6 declares the actual
expected wall clock with its basis before running, as always, and the bound with it.


**Unchanged: the bar.** 3-seed claim-form J_sonde **≤ 0.10958**, the G1 single-reference level, 8.67 % below our
0.11998 claim form, computed and not chosen. **Unchanged: inner split only**, no validation or test number, G-DO
closed, and no claim without a stamped entry. **Unchanged: both outcomes are worth the compute.**


## 4. Two checks M6 must make first, and one honest caution

**(a) Provenance of the Q̂ on disk.** The three artefacts come from `sota_gbm_C2a_*`, the C2a lever run. Before
any of them is used, M6 confirms they were produced under a stamped code state, that they cover the inner cell,
and that C2a's own exclusions did not leak a held-out row into them. A Q̂ built under a different split is not a
usable input, however convenient.

**(b) Coverage, counts only.** How many inner-cell site-days carry a finite Q̂. Counts, never values. If coverage
is thin the member is scored on fewer rows and that is reported, not rounded away — the row-count discipline that
an independent review had to force on SENTINEL-Orbit tonight applies here before anyone has to find it.


**The caution.** C2a is also the lever run M6 reported as showing auxiliary-task interference — nitrate 15.5 %
worse. That was discharge used as an auxiliary **target**, which is a different mechanism from Q̂ used as an
**input**, and the two must not be conflated in either direction: C2a's interference is not evidence against this
experiment, and it is not evidence for it either. The experiment is worth running because the diagnostic says 73 %
of the error is shared, structured and time-varying, and because the one implemented pathway aimed at exactly that
has never been tried.

