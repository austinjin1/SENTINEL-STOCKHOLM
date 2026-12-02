# Lead design specification — the discharge-as-input experiment (SENTINEL-Hydro)

Written by the campaign lead, 2026-11-13 22:55 EST (time from `date` in the same command). **Status: a design
specification. It is not a stamp, not a pre-registration, and not an authorisation to fit anything.** M6 must
write its own pre-registration entry from this, and the lead must stamp that entry, before a single fit runs. It
is written now, while every workstream agent is offline, so that the design exists before any number does.


## 1. Why this experiment, and why it is the only lever the evidence leaves open

The residual diagnostic of 2026-11-13 (rule `1414b7e3a2231c80…`, addendum `756fd3ebf2abcc06…`, both sealed before
any statistic existed) returned **indeterminate** on both temperature endpoints, and the shape of that
indeterminacy is the finding:


| endpoint | S (shared) | S CI | K (structured) | R²_cv (static covariates) | between-site | seasonal | day-scale |
|---|---|---|---|---|---|---|---|
| `temp_c_mean` | **0.7337** | [0.7158, 0.7570] | 0.5119 | **-0.2279** | 0.178 | 0.334 | 0.488 |
| `temp_c_7dadm` | **0.7327** | [0.7188, 0.7554] | 0.5669 | **-0.4968** | 0.203 | 0.364 | 0.433 |

Read that as three facts. **(a) About 73 % of the error variance is common to all three model families** — the v1
EA-LSTM, the GBM bag and the physics members make the *same* errors, on 184 and 168 sites over 462,998 and 483,786
cells. **(b) That common error is structured but time-varying**: seasonal 33% and day-scale 49% against only 18%
between-site. **(c) Static catchment attributes cannot reach it** — cross-validated R² is **negative** (-0.228 and
-0.497) against in-sample 0.132, which is the signature of covariates that fit noise and generalise nowhere.


**This explains the campaign's whole pattern at once** and should be stated that way rather than as a local
result. Three unrelated families tie inside noise because they share their error. Stacking gains a little because
it averages the ~27 % that *is* independent, and then stops. More capacity does not help. More rows of the same
kind do not help — SENTINEL-Microbe measured exactly that, +517 events for +0.01. The error is not where
architecture or sample size can reach.


**And it names the lever.** A time-varying, physically dominant driver is missing from the input set. The
diagnostic's own recorded bound says which one: *discharge has only ever been an auxiliary target, never an input,
so "no headroom" is established for labels and for architecture within our input set, not for inputs.* Discharge
is the first-order control on a reach's thermal response — it sets thermal mass and residence time, and it varies
seasonally and at day scale, which is precisely where the shared error lives. The published work we are measured
against (Rahmani et al. 2021) uses observed streamflow in its **best** variants, and we excluded it. This
experiment runs the test we never ran.


## 2. The two-step structure, which is the integrity core of this design

**This must not be run as one experiment, and an observed-discharge win must never be reported as a SOTA claim.**
The reason we excluded in-situ discharge was not an oversight: the project's premise is prediction at
**unmonitored** sites, and a model that needs a gauge at the reach it is predicting does not serve that premise.
So the design is two steps with different status:


**Step 1 — ORACLE (a headroom measurement, never a claim).** D1's architecture, unchanged, with **observed**
discharge added as a dynamic input. Its only purpose is to measure *how much of the shared residual is reachable
at all*. It is labelled oracle in every row and every sentence, and it is **structurally barred from being a claim
configuration** — the entry must say so and the code must refuse to register it as a candidate.


**Step 2 — DEPLOYABLE (the only possible claim), run only if step 1 clears its bar.** The same architecture with
observed discharge replaced by discharge **predicted from forcings alone**, so no in-situ measurement at the
target reach is required. Step 2 must clear the bar **independently**; step 1's number licenses nothing about it.
If step 1 succeeds and step 2 fails, the honest result is *"the headroom exists and we cannot reach it without a
gauge"* — which is a real and publishable finding, and is reported as such rather than buried.


## 3. The bar, computed rather than chosen

Our current claim configuration is D1's no-grab form at 3-seed J_sonde **0.11998**. The binding pre-registered
comparator is **G1 at 0.10958** — a *single* reference model, not a stack — with G2 at 0.10976 a hair behind it;
R-TD sits at 0.12085 and the references-only stack at 0.10996. A claim must beat R-TD **and** G1 **and** G2
**and** P, so **G1 is the bar and it is 0.01040 away, which is 8.7% of our current figure.**


**Decision rule, to be fixed in M6's entry with this arithmetic, before the first fit:** an arm continues only if
its 3-seed claim-form J_sonde on the inner split is **≤ 0.10958** — that is, it reaches the G1 reference level.
The figure is *derived*: it is exactly the gap to the binding comparator, not a threshold anyone picked. Reducing
J by 8.7% requires removing roughly 16.6% of the error variance, which is about 23% of the shared component — a
demanding but not absurd target if discharge is a genuine driver.


**Both outcomes are worth the compute, which is why the experiment is worth running.** If the oracle arm clears
the bar, we have located real headroom, identified its physical cause, and opened a path to a defensible claim. If
it does not, then stream temperature at unmonitored sites is input-limited **beyond discharge as well**, and we
will have the strongest evidence anyone has produced for that ceiling — far stronger than "our architectures did
not win".


## 4. Conditions, all binding on M6's entry

**(a) Data availability is a counts-only check, done first and recorded before any fit.** Discharge exists in our
tables as an auxiliary target; whether it exists as a usable *dynamic input series* over the inner cell is an open
question. M6 reports the count of site-days with discharge present over the inner cell — counts only, never values
— and if coverage is too thin the experiment does not run and that is the result.

**(b) Inner split only.** No validation number, no test number, no England row. The arm is not a claim candidate
until the lead stamps one, and G-DO stays closed regardless of what this returns.

**(c) The stop rule is written with its arithmetic before the first fit, and the lead checks the file's mtime
against the first fit's start time.** This is not a formality: D2's negative is credible precisely because
`stop_rule.json` was written at 14:39:32 against a first fit at 14:39:45, and the lead verified those thirteen
seconds against the filesystem.

**(d) Cost declared with its basis, and bounded.** D2's three-point grid cost 0.8 GPU-h at seed 0. This arm is
D1's architecture plus one input channel, so the same cost class: three seeds project to roughly 1.0 GPU-h.
**Bound: 2.5 GPU-h, after which the job stops and reports.** Rule 7 applies at launch — an explicit permitted card
list **and** a memory figure, the list containing every card passing all three tests, and if none passes the job
is not launched at all. GPU 2 is never ours.

**(e) The oracle label travels with every number step 1 produces**, in the registry row, in the entry and in any
write-up: *this configuration uses observed in-situ discharge at the prediction reach and is therefore not a
deployable claim; it measures available headroom only.*

**(f) The DO endpoints are out of scope here and the reason is recorded.** The diagnostic returned **not
computable** for both DO endpoints — 13 basin groups against a pre-registered minimum of 15 — so the DO question
is **unanswered, not answered negatively**. M6's earlier reading that DO carries the headroom remains untested. It
needs more groups, not a different model, and conflating "not computable" with "no effect" would be exactly the
error this campaign has been guarding against all day.


## 5. What this specification does not do

It authorises no fit, no data acquisition, no GPU job and no claim. It changes no threshold, metric or comparator,
and it does not reopen the D2 stop, the arch-v2 round's negative answer, or G-DO. It does not license reporting
the oracle arm as a model. The next step is M6's own pre-registration entry, written from this, which the lead
must stamp before anything runs.


Asserted against 88,842 registry rows and the sealed diagnostic artefacts by the generator of this file, which
refuses to write if any check fails: the rule and addendum hashes, the indeterminate verdict on both temperature
endpoints, S > 0.5 and K > 0.5 and **R²_cv < 0** on both, not-computable with 13 < 15 groups on both DO endpoints,
and the four comparator figures (0.11998, 0.10958, 0.10976, 0.12085) each matching their registry rows to within
5e-5 with superseded rows dropped.

