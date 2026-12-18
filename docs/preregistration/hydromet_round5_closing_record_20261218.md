# M6 SENTINEL-Hydro, round 5: closing record (2026-12-18)

**Written** 2026-12-18 by the M6 workstream agent (AI-assisted), at the lead's instruction to close the line. Work
described here ran 2026-12-15 and 2026-12-16.

**This record supersedes `docs/preregistration/hydromet_round5_amendment_draft.md` (sha256 `dc0b39e9…`), which was
never stamped and is not to be reviewed.** It proposed a round whose arm has since failed; reviewing it would be a
review of a question already answered.

**Basis:**
- lead ruling 01 `hydromet_round5_lead_ruling_01_20261215.md` (row `3c3be2d39ad5`): round 5 is a **single-arm round**
  and R5-S failing **ends the line**, with no reserve promoted after a disappointment;
- the erratum (row `e8c2c99778e4`), the freeze-glob determination (`7fddec3997e3`), the enumeration ruling, the
  evidence-first ruling (`60fe3a07250a`) and the threshold adoption (`8de28ef452ef`);
- round 4's closing record `hydromet_round4_closing_record_20261215.md`;
- the R5-S result `hydromet_round5_r5s_result_20261216.md`;
- deviations entries 01–04.

**This is not a null result and should not be read as one.** Round 5 closed a line with measurements rather than
exhausting it with attempts, and it produced two methodological findings the project did not have before.

---

## 1. Outcome: R5-S fails. The physics-hybrid line is closed

R5-S — the frozen G1c recipe on an **expanded static description** drawn from the same global RiverATLAS product —
was round 5's only arm. Both of its pre-registered configurations were fitted on all six LORO-dev folds at seed 0 and
**both are worse than their own control.**

Pooled J_T on the K2 common cells (3,018,757 `temp_c_mean` / 3,123,883 `temp_c_7dadm`), record
`$RUNS/hydromet/round5/diag/r5_arm_scores.json`, sha256
`07133d31d5cc8f2ef9d8863f9051eefc8e0bb46577f5cb6cabc7f5fe717d685d`:

| Configuration | static cols | features | `temp_c_mean` | `temp_c_7dadm` | **J_T** | vs `base40` | folds better |
|---|---|---|---|---|---|---|---|
| **`base40`** (control) | 41 | 86 | 0.095884 | 0.110487 | **0.10318563247904725** | — | — |
| `expanded_subset` (**primary**) | 58 | 103 | 0.097216 | 0.110637 | **0.10392631982003406** | **−0.718 %** | 3/6 |
| `expanded` (sensitivity) | 85 | 130 | 0.097532 | 0.110584 | **0.10405807204865039** | **−0.846 %** | 4/6 |

Neither clears the stamped round-4 bar (0.09894224), neither beats H-C's in-sample oracle ceiling
(0.09935154642545987), and neither improves on `base40`. The primary configuration is worse on **both** endpoints.

**The control is the governing comparison and it is sound.** `base40` is M6's own refit of the frozen recipe on the
stamped 40 statics; it scores 0.10318563247904725 against round-3 G1c's registered 0.10319632896706238, a difference
of 1.07e-5 — the fixed refit offset of deviations entry 04. Scoring the expanded configurations against round-3 G1c
would have confounded the attribute effect with that offset; scoring them against `base40` — same code, same
environment, differing only in the added columns — does not.

**Consequences, under ruling 01:**
- R5-S stops and is reported. **The physics-hybrid line for SENTINEL-Hydro is closed.**
- **No reserve arm is promoted.** R5-B (amplitude composition) and R5-A (day-resolved donor anomalies) were withdrawn
  before any fit and are not revived.
- **X-KNN-S was specified and NOT run** (§4).
- No seeds 1–2, no gate G-T, no U-1 read, no England value, no test look of any kind. The England T-E block stays
  **unseen** and U-1's keys-only lock (row `f2195f5a0fc6`, `label_values_read: false`) stays unopened.

## 2. The rows and records behind it

| Item | Record |
|---|---|
| D1 headroom (H-A to H-E) | `r5_headroom.json`, sha256 `821d2aa5873ca1ce3736f9f4f351ac77595598ffeae4a2ab24fa5fd2bc9a72f5` |
| D2 confound controls (C-1, C-2) | `r5_confounds.json`, sha256 `ba989ae55329599a3c06abd1ca784b97658f9374d3e92d08d929f6a329934d56` |
| D3 attribute screen | `r5_attr_screen.json`, sha256 `55b8854e4d67b3dfb322b94e76977e4db6fd8ffe8cd9faa6dec387213910cbe5` |
| D4 permutation/subset controls | `r5_d4_controls.json`, sha256 `ab7dc0e2be2f54507f1af51771020df7b22404bbbd0460636c1c048dfc5e8534` |
| Gate-threshold calibration | `r5_gate_calibration.json`, sha256 `51e351db4f4c2bbf6561e25845ce2c702e8f02e740e1ad9286e72443cefbcfba` |
| Arm scores | `r5_arm_scores.json`, sha256 `07133d31d5cc8f2ef9d8863f9051eefc8e0bb46577f5cb6cabc7f5fe717d685d` |
| England schema lock (keys and nulls only) | `hydromet_round5_ea_schema_lock.json`, row `036e8c2c29ed`, `label_values_read: false` |
| Reproduction gates, 6 of 6 passing | `$RUNS/hydromet/round5/loro/base40/<fold>/s0/gate_repro.json` |
| Code-pin entries | v1–v11, rows `2f249124e0f6` … `7f3bccf3fc8e`; **v8 is VOID** (§5) |

**Compute.** Round-5 arms cost **20.91 CPU-h** (`base40` 3.50, `expanded_subset` 7.40, `expanded` 10.01) plus about
0.5 GPU-h of screens on GPUs 8 and 9, taken through the lock helper. **GPU 2 was never requested.** The ≈50 GPU-h
R-SDc of round 4 was never revived.

## 3. Two findings. These are the most valuable things round 5 produced

### F-1. The two G-T criteria disagreed on real data, and the fold count read the worse arm favourably

`expanded` wins on **4 of 6 folds** and is the **worse pooled arm** (0.10405807 against `expanded_subset`'s
0.10392632 and `base40`'s 0.10318563). Its losses fall on R4_plains_texas and R5_southwest_basin, and the pooled
metric weights by cells.

| Fold | `base40` | `expanded_subset` | `expanded` |
|---|---|---|---|
| R1_northeast | 0.067048 | 0.067972 | 0.066370 |
| R2_southeast | 0.057780 | 0.060777 | 0.057346 |
| R3_midwest_greatlakes | 0.049256 | 0.048062 | 0.044793 |
| R4_plains_texas | 0.146074 | 0.145893 | **0.151167** |
| R5_southwest_basin | 0.103863 | 0.109383 | **0.111699** |
| R6_pacific | 0.132208 | 0.131175 | 0.131497 |

**Under a fold-count criterion alone this arm reads favourably and is worse.** This is the first time on real data
that gate G-T's pooled criterion and its ≥4-of-6 fold criterion have disagreed, and it is the justification for
carrying both: either alone is defeatable by an arm that wins the small folds and loses the large ones. Any later
gate in this project should keep both, and should expect them to disagree rather than treat disagreement as a
defect.

### F-2. A cheap screen can prove information exists and say nothing about whether an architecture can use it

Every cheap control on the attribute hypothesis passed, and the fitted arm went the other way.

| Screen | Result |
|---|---|
| D3, climatology-only arm, kNN | **+14.20 %** from the added columns |
| D3, same arm, ridge | **+12.26 %** |
| D4 permutation (capacity control) | capacity share **−1.155** (kNN) and **+0.146** (ridge): the gain was *information*, and permuted columns were **worse than not having them** |
| D4 subset against full | the 17-column principled subset **beat all 44** on ridge |
| England schema lock | **84 of 84** columns present, **zero** missingness |
| Two estimators of different inductive bias | agreed on direction |
| **The fitted arm** | **−0.718 % (primary), −0.846 % (sensitivity)** |

The screens measured a **climatology-only** arm, which has nothing but attributes to work with. The real arm already
has the forcings, the dynamic channels and 86 features; 17 or 44 further static columns add split candidates without
adding anything the recipe can use, and the arm pays for them.

**Stated as the methodological finding it is:** establishing that information is present, that it is information
rather than capacity, that it is available in both domains, and that two unrelated estimators agree on its sign,
**does not establish that a given architecture can convert it.** No further control on the screen could have revealed
this — the screens were well constructed and they were measuring a different question. **Only the arm could answer
it.** The practical consequence for any later round: a cheap screen earns a fit, it does not substitute for one, and
the fit must be budgeted from the start rather than treated as confirmation.

## 4. X-KNN-S: specified, not run, and why

X-KNN-S — the frozen recipe fed donor climatology with donors selected on the expanded attributes — was specified in
the amendment draft's §4 as **the comparator R5-S had to beat** under gate criterion 4, after X-KNN on the stamped 40
attributes beat all nine round-4 arms (0.10282337813362369, row `89e24968bd4a`).

It was **not run**, on M6's recommendation and the lead's decision. An arm that loses to its own `base40` control
leaves a comparator nothing to adjudicate: X-KNN-S exists to answer "does R5-S's gain need R5-S", and there is no
gain. The cost would have been about 18 CPU-h, since §2.10's erratum established that X-KNN is a **fitted LightGBM
arm** at about 3.0 CPU-h per fold and not the lookup table this campaign briefly believed it to be.

A genuine donor-climatology **lookup** was measured once, incidentally, when the X-KNN-S script's self-validation
refused to write: **J_T 0.253608**, about 2.5× worse than the arms. That number is the erratum's evidence and is not
carried forward as a comparator.

## 5. Incidents

| Entry | Incident | Status |
|---|---|---|
| Dev 01, D-1 | Four round-5 development scripts were created at `scripts/eval/hydromet_r5_*.py`, matching `hydromet.guard.FROZEN_GLOBS`' own `scripts/eval/hydromet_*.py`, and moved `hydromet.guard.scoring_code_sha256()` from `61a36033…` to a state including them. **M6's own workstream, M3's error.** | Moved to `scripts/eval/hydromet_r5/`; all four sha256 unchanged by the move; hash reverted to `c65abc51…`, exactly the independently computed value without them. **Of eleven reachable scoring functions, exactly one ever moved.** Guard: `freeze_globs.py` discovers all 54 globs across 11 sources; `test_hydromet_r5_freeze_isolation.py`, 12 tests, positive control on M3's actual incident path |
| Dev 01, D-2 | The v1 freeze's `scoring_code_sha256()` has not reproduced since round 3: 48 round-3/4 scripts landed inside the globs. **Not round 5's doing.** | **RULED** (enumeration ruling): a freeze is verified against its recorded enumeration. 46 enumerated files, **0 modified, 0 missing**, reproducing `5bd7d329…` exactly. Consequence M6 measured and reported: **all seven workstreams' verifiers sit inside their own freeze globs**, so none can implement the ruling in place; `freeze_verify.py` lives outside every frozen set, with 8 tests and positive controls |
| Dev 01, D-3 | D1–D4 and the England read ran under `base`, not the project's `sentinel2`. Found when the arm died on `ModuleNotFoundError: lightgbm` | Records stand on measurement: D1 reproduced all nine K2 J_T to 1e-9 and D4 reproduced D3 to 16 significant figures. **It also corrected M6's TabPFN report:** the package is **present in `sentinel2` and `sentinel2-live`** (import fails only on an sklearn incompatibility) and **importing cleanly at v10.2.0 in `tabpfn_r3`**, past the non-commercial line the project's own requirements drew. Stamped `286782b96b0b`, referred to the owner, unactioned |
| Erratum `e8c2c99778e4` | M6 described X-KNN as "a lookup table with no fitted model" and the lead repeated it into a stamped ruling. It is a **fitted LightGBM arm** | Caught by the X-KNN-S script's self-validation, which produced 0.253608 against the registered 0.10282337813362369 and **refused to write**. "A lookup beat the field, therefore the estimator is not what binds" withdrawn; the architecture-matched A1-vs-X-KNN reading at 0.083 % is **better** founded than the framing it replaced |
| Dev 02 | The R5-S reproduction gate failed on R3: `temp_c_mean` off by 0.110889 °C where R4-D13 said bit-identical, `temp_c_7dadm` bit-exact where R4-D13 said 0.0949 °C — **the inverse**, under a member configuration identical field for field | R4-D13's weighted-grab-rows hypothesis, flagged "not yet proven", is **disproven**. Round 4's verdict unaffected: G-S used round-3's *stored* predictions, RMS 0.0076 °C is ~0.3 % of a 2.6 °C error RMSE, and the margins were 3.84 % relative. The G-S record's 7-DADMax-only disclosure is recorded as **incomplete** and, per the lead, **not edited** |
| Dev 03 | The old `temp_c_7dadm` bound was itself **3.02× too tight**: R2 measured RMS 0.013895 against a 0.0046 limit. Relaxing only the visibly failing endpoint would have left R2 failing | Threshold calibrated from all six folds and adopted (`8de28ef452ef`): symmetric, max \|Δ\| ≤ 0.15 °C and RMS ≤ 0.02 °C, plus member-configuration identity, separation 33.2× / 32.7×. **Reproduction-gate threshold only, never a claim threshold.** All six gates re-run under it: **6 of 6 pass, 17 member fields identical per fold** |
| Dev 04, D-5 | **Code-pin entry v8 pinned a script that could not run.** The disclosure edit deleted `EXTRA`, `SUBSET` and `CONFIGS`; the sha256 matched and the script raised `NameError`. A pin records identity, not runnability | **v8 is VOID.** Pin registration now imports every round-5 module and script and refuses an entry pinning one that does not, with both controls exercised; `import_smoke` recorded in each entry. v9 supersedes |
| Dev 04, D-6 | M6 reported an equivalence check as confirmed **before it had run** — comparing `gate_repro.json` with a `cp` of itself, after keying a watcher on a wrapper PID | Caught on the missing log lines and a superseded key in `info.json`. Waits are now keyed on the **artefact's modification time**, and an equivalence check must confirm the artefact was rewritten before comparing. Properly run afterwards: v9 reproduces v7 at full precision |
| Dev 04, D-4 | The refit offset is **deterministic**, not run-to-run non-determinism: three independent runs agree to every recorded digit on all six folds and both endpoints | M6's own "general non-determinism, no explanation to be had" **withdrawn** — the same error as R4-D13 one level up. Measured position: deterministic within an environment, reproducible, recipe verified unchanged by 17-field member identity, **cause not established**, and no round-3/4 run record pins interpreter or library versions. `env_versions` now recorded on every run |

## 6. What the campaign established

Progress on this task needs **new observations** — not new models, and not new attributes derived from the same
products. Four facts support that, each measured rather than argued:

1. **The arm family is closed, by an upper bound.** An in-sample oracle convex combination of all nine round-4 arms,
   with weights fitted on the very cells it is scored on, reaches only **0.09935154642545987** against the
   0.09894224 bar and fails. No honest reweighting, stacking or selection over those arms can pass, including fits
   nobody has run. The only clearing oracle is affine, at 0.0977, and works through a **−0.65 °C global intercept** —
   a bias correction, not a model.
2. **The error is overwhelmingly a site-level bias.** Site offset plus seasonal cycle is **77–82 %** of every arm's
   MSE, and removing the per-site mean error alone takes G1c from 0.103196 to **0.057312**.
3. **More attributes from the same products provably do not reach it.** The information is present and measurable
   (F-2), available in both domains with zero missingness, and the fitted arm is **worse** with it in both
   configurations.
4. **The day-to-day residual is common-mode across unrelated families** — 0.84–0.91 between boosted trees, a lumped
   air2stream ODE and an entity-aware LSTM — making it an **input** limitation and not an architectural one.

And two candidate mechanisms were specified, bounded and **withdrawn before a single fit**: amplitude composition,
because every honestly available amplitude is *worse* than G1c's existing form (honestly reachable share **−0.64**);
and day-resolved donor anomalies, because the regional signal is already supplied by the gridded forcings (marginal
information **13 %** of the naive prediction at the distances leave-region-out permits).

## 7. Lessons for any later Hydro round

1. **A cheap screen earns a fit; it does not substitute for one** (F-2). Budget the fit from the start.
2. **Keep both gate criteria and expect them to disagree** (F-1). A pooled metric and a fold count are defeatable in
   different directions.
3. **Compare the configuration, not only the values.** A value mismatch under a field-for-field identical member
   configuration is numerics; without the configuration comparison the two are indistinguishable.
4. **Reproduce before you report.** It paid for itself four times here: it caught a misreading inside a stamped
   ruling, a wrong-environment execution, a disproven causal attribution, and a vacuous equivalence check.
5. **Calibrate instruments against a population, not against the observation that failed.** Fitting the threshold to
   the endpoint that visibly failed would have left another endpoint failing, 3.02× over its own bound.
6. **A pin records identity, not runnability.** Import what you pin.
7. **Assert non-membership against every freeze glob before creating a file**, programmatically and against all of
   them. A claim of isolation is a measurement.
8. **Verify a freeze against its recorded enumeration**, never a re-expansion of its globs.
9. **Permission is not the test; what the action would do to the inference is.** Two folds passed their gates and
   `expanded` was already permitted on them; running only those would have been selecting folds on an outcome.
10. **Record the environment.** Round 3 and round 4 pinned code by sha256 and pinned nothing about the interpreter,
    and that is why a reproducible, deterministic offset cannot be attributed today.
