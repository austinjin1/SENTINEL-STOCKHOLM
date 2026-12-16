# M6 SENTINEL-Hydro, round 5: deviations entry 03 — the refit-noise distribution, and a calibrated
# reproduction-gate threshold proposed for the lead (2026-12-15)

**Written** 2026-12-15 by the M6 workstream agent (AI-assisted), under lead ruling **`60fe3a07250a`** (evidence base
first, threshold second). Entries 01 and 02 are pinned and are not edited.

**Status: the threshold below is PROPOSED, not applied. The expanded runs remain blocked by the arm's own gate.**
`r5s_arm.py` still carries the old asymmetric tolerance; no line of it has been changed.

Evidence: `$RUNS/hydromet/round5/diag/r5_gate_calibration.json`, sha256
**`51e351db4f4c2bbf6561e25845ce2c702e8f02e740e1ad9286e72443cefbcfba`**, from
`scripts/eval/hydromet_r5/gate_calibration.py`, run under the `sentinel2` project environment. The six per-fold gate
records it reads are each a refit of the frozen G1c recipe compared against round-3 G1c's registered predictions.

---

## 1. The noise distribution, all six folds

| Fold | `temp_c_mean` max \|Δ\| | RMS | `temp_c_7dadm` max \|Δ\| | RMS | Affected |
|---|---|---|---|---|---|
| R1_northeast | 0.0261679 | 0.000953 | **0** | 0 | **tw only** |
| R2_southeast | **0** | 0 | 0.0570259 | 0.013895 | **d7 only** |
| R3_midwest_greatlakes | 0.110889 | 0.007591 | **0** | 0 | **tw only** |
| R4_plains_texas | **0** | 0 | **0** | 0 | **neither** |
| R5_southwest_basin | 0.0925627 | 0.004870 | **0** | 0 | **tw only** |
| R6_pacific | **0** | 0 | **0** | 0 | **neither** |

Finite-cell masks are identical in every fold and every endpoint. Each fold's member configuration matched its
round-4 counterpart where one exists.

## 2. The lead's second question: **yes, the affected endpoint varies by fold**

Three folds show `temp_c_mean` affected, one shows `temp_c_7dadm`, two show neither, and **no fold shows both.**
`temp_c_mean` reproduced bit-exactly in 3 of 6 folds; `temp_c_7dadm` in 5 of 6.

**So the non-determinism is confirmed general and there is no structural rule to write.** Round 4's hypothesis that
weighted grab rows are the mechanism is not merely unsupported but contradicted in both directions: the weighted
member's endpoint reproduced exactly in five folds of six, while the unweighted direct member failed in three. Which
member drifts appears to be a property of a particular run, not of the recipe.

**And the old `temp_c_7dadm` tolerance was itself too tight.** R4-D13 set RMS ≤ 0.0046 °C; R2_southeast measured
**0.013895 °C, 3.02× that**. Relaxing only the `temp_c_mean` side — the obvious reading of entry 02 — would have left
R2 failing. That is what calibrating from a distribution catches and fitting to one observation does not.

## 3. The false-negative argument (ruling condition 2)

A threshold is judgeable only against the size of a real change it must catch, so that size is **measured**, from the
registered prediction files, on the same cells:

| Comparison | What it is | `temp_c_mean` max / RMS | `temp_c_7dadm` max / RMS |
|---|---|---|---|
| g1c vs **x_knn** | the frozen recipe **plus two input columns** | 3.908 / 0.5153 | 4.021 / **0.4548** |
| g1c vs **g1c_ta** | the same family, air-temperature-restricted featureset | 5.532 / 0.5436 | **3.682** / 0.5250 |
| g1c vs a1 | the recipe plus two donor-physics columns | 8.363 / 0.7833 | 5.516 / 0.6964 |
| g1c vs g2c | a different GBM variant | 11.35 / 0.8888 | 9.372 / 0.7202 |

`g1c vs x_knn` is the governing yardstick: it is "the frozen recipe with extra input columns", which is **exactly the
kind of change R5-S makes**. The smallest real change anywhere in the set is max 3.682 °C / RMS 0.4548 °C.

**Separation from the noise floor: 33.2× on max \|Δ\|, 32.7× on RMS.**

## 4. The proposal

> **Symmetric, applied identically to both endpoints: max \|Δ\| ≤ 0.15 °C AND RMS \|Δ\| ≤ 0.02 °C, together with
> member-configuration identity.**

**Condition 1, symmetry.** §2 shows nothing structural distinguishes the endpoints, so nothing in the threshold
does. One pair of numbers, both endpoints.

**Why these numbers.** They bound the measured distribution with modest margin and nothing more: 0.15 against a
largest observed max of 0.110889 (1.35×), and 0.02 against a largest observed RMS of 0.013895 (1.44×). They are set
from the distribution across all six folds, not from the fold that failed.

**Condition 2, the false-negative argument.** To pass this gate, a real code difference would have to move
predictions by less than RMS 0.02 °C — **1/23 of the smallest real recipe change measured** (0.4548 °C) and 1/26 of a
single-channel featureset restriction (0.5250 °C). In context: the arms' error RMSE is about 2.5–2.7 °C, so RMS
0.02 °C is ~0.8 % of the error and moves a pooled MSE/Var by order (0.02/2.6)² ≈ 6e-5 — roughly three orders of
magnitude below the 2 % gate margin.

**What it would therefore fail to detect, stated plainly:** any change whose effect is under RMS 0.02 °C — a no-op
refactor, or a change touching a very small number of cells by small amounts. **The threshold is not a proof of code
identity and must not be read as one.** That is why the proposal pairs it with the second requirement:

**Member-configuration identity, required alongside the value tolerance.** The R3 gate established that a value
mismatch under an *identical* configuration is numerics rather than a code difference — every member matched field
for field (386 / 63 / 1065 trees; 103 / 86 / 86 columns; 1,607,363 / 991,276 / 1,056,030 refit rows; grab weight
2.120174964402941). **Comparing values alone cannot distinguish numerics from a code change; comparing the
configuration can.** A configuration difference is a hard failure at any value tolerance, which covers much of what
the tolerance alone would miss — including the no-op-refactor case, since a refactor that changed the fit would move
a member field.

**Condition 3.** This is a **reproduction-gate threshold and never a claim threshold.** No claim, margin, gate
decision or label may cite it. It answers one question only: is this code path the same recipe as the one that
produced a known quantity. Round 5's actual bar remains §5's criteria, including J_T < 0.0993515.

## 5. What M6 has not done

- The tolerance in `r5s_arm.py` is **unchanged**; `expanded` and `expanded_subset` remain blocked for all six folds.
- The round-4 closing record and its 7-DADMax-only disclosure are **not edited**, per the lead's instruction that the
  record is an account of what was known then.
- No claim, no registry row for any arm, no England value, no test read.

**Requested:** a ruling on §4. On a ruling to adopt it, M6 pins the changed gate as code-pin entry v7, re-runs the six
`base40` gates under it — they are cheap and already characterised, so re-running is the honest way to show the
threshold passing a distribution it was calibrated on rather than asserting it — and only then starts
`expanded_subset`.

---

## Records

| Item | Location |
|---|---|
| This entry | `docs/preregistration/hydromet_round5_deviations_03.md`, 0664 |
| Calibration record | `$RUNS/hydromet/round5/diag/r5_gate_calibration.json`, sha256 `51e351db4f4c2bbf6561e25845ce2c702e8f02e740e1ad9286e72443cefbcfba` |
| Calibration script | `scripts/eval/hydromet_r5/gate_calibration.py` |
| Six gate records | `$RUNS/hydromet/round5/loro/base40/<fold>/s0/gate_repro.json` |
| Entries 01, 02 | `hydromet_round5_deviations_01.md`, `hydromet_round5_deviations_02.md` (not edited) |
| Lead rulings | `3c3be2d39ad5` (01), `e8c2c99778e4` (erratum), `60fe3a07250a` (evidence first), `7fddec3997e3` (freeze globs) |
