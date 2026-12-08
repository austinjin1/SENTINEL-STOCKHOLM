# Verification: M6 SENTINEL-Hydro code-pin v8 (Pc-Q stable integration) and the England runaway question

**Timing.** Every time below is from command output (`date`, `ls`, `stat`, `ps`, registry timestamps).
- My first command for this task printed **16:13:17 EST**.
- The `date` immediately before writing this file printed **16:32:40 EST**.
- The review was read-only. It ran CPU only, at nice 15 with 4 threads, one run at a time, and read no England value.

**Entry:** `docs/preregistration/hydromet_round3_code_pins_v8.json`
- sha256 `66f2f6d8f16305a50a35189e3f88fd6fb25ea3eef29cd7fffd51b06ac440e7b3`, file time 16:31:06.066 (`ls`);
- row **`b8906e315273`**, registry timestamp 21:31:06 UTC, `pre_review` true. It supersedes v7 `ac9431fafc3a`.
- **181 files**, every hash matching the disk at the `date` 16:31:24.
- **v7 → v8:** 0 changed, 0 removed, 18 added.

## Verdict: **PASS for everything verifiable now. The re-run and the re-marked rows are pending**

- **Verified:** the stable integrator, its tests, the unchanged runner, θ and Q̂ path, and the superseding.
- **Not yet verifiable:**
  - the real-data stability check;
  - the re-marked counted rows;
  - the donor-level comparison.

  They need the stable Pc-Q re-run, which **started at 16:31:42** (`ps`: PID 1346943, fold R1) and is in progress. The checks for when it finishes are listed in §5.
- **Separate finding (England):** C1-B's runaway cannot be excluded statically (§6). The lead needs to rule on a pre-look guard.

## 1. The stable integrator, `r3/a2sq_stable.py` (`96bb621dcae88e53…`, pinned by v8)

**Same equation.**
- It uses the same parameters, the same θ clip [1e-3, 1e3], the same forward-filled forcing, the same start value and the same clip at 0.
- **Where k = a3·θ^−a4 ≤ 2**, it takes the frozen explicit step, written as the same expression in both numpy and torch.
- **Where k > 2**, it takes the exact one-day solution of the same linear equation, with the forcing held: `E + (Tw − E)·exp(−k)`, where E = (a1 + a2·Ta + a5·s)/a3. That is stable for any k.

**Scope of the swap.** `installed()` swaps only `sentinel.hydromet_sota.physics.air2stream_q_simulate`, for one process. It refuses to stack and restores on exit or error.
- So Pc-Q's **calibration and prediction** both use it.
- `r3.a2s`, used by C1-B and the free head, keeps the frozen function, which it imported by name.

**Caveat (Info).** The exact step moves towards E, and E does not depend on θ.
- A donor whose equilibrium is physical at the target's forcing therefore stays physical.
- My probe with an unrealistic donor gave up to 215 °C: E is 290 °C for a3 = 0.01 with the test's a1, a2 and a5.
- The synthetic tests use E < 45 by construction. **The binding test is the real-data check (b)** (§5).

## 2. The tests (`tests/test_hydromet_r3_a2sq_stable.py`, `c7aa4e9a7db25414…`, pinned by v8)

**7 of 7 pass** on the exact v8 bytes (`date` 16:29:05 to 16:29:12):

| Ruling's test | What the test shows |
|---|---|
| (a) | numpy is bitwise equal, and torch equal, to the frozen code on every stable-prefix cell. Both sets are large |
| (b) | The stable output is finite and within [0, 45] °C for θ down to 0.02 and down to 1e-3 |
| (c) | On the same inputs the frozen output has more than 100 cells out of range |
| Exact step | Equals the limit of explicit sub-steps (within 1e-3) |
| Gradients | Finite at θ = 1e-3 |
| Swap | Scoped to one process |
| Diagnostics | Records (a), (b) and (c) per call |

**The test fails on the frozen integrator.** A mutant that sets `air2stream_q_simulate_stable = FROZEN` (`date` 16:32:30 to 16:32:36) makes **5 tests FAIL**, including (b) (the physical range), the exact-step limit, the extreme-θ gradients and the diagnostics. Only the two (a) equality tests pass, trivially.

## 3. Runner, donors, θ and Q̂ are unchanged

- **The runner.** The pinned runner `scripts/train/hydromet_r3_loro_pcq.py` is unchanged from v4 to v8 (`61078b7be8f4`). The wrapper `hydromet_r3_loro_pcq_stable.py` (`bc4857d1…`) runs it unchanged, after verifying that the entry pins the wrapper, the module and the runner. It refuses a fold whose frozen run is still in place, and writes `integrator.json` and `stability_diag.json` per fold.
- **Donor rule.** Unchanged: `PcQSchema` over the 40 schema statics, k = 10, 300 iterations, lr 0.05, ≥ 365 observed days, NSE ≥ 0.5, and Pc's folds and donor contract.
- **θ.** The frozen `Air2StreamQ.set_qhat` (`physics.py` `6818be34`, unchanged from v4 to v8), with the same clip in the stable integrator.
- **Q̂.** The same six artefacts. The runner checks provenance, sha256 against `qhat_info` and site order; `rows_counted_v2` requires each fold's Q̂ sha256 to equal the C1-checked one.
- **Donor parameters can differ.** Calibration now integrates with the stable scheme. A donor whose own calibration path crossed k > 2 can end with different parameters, or cross the NSE threshold. The comparison is item 3 of §5.

## 4. The superseding, applied at 16:31:35 EST (registry 21:31:35 UTC), under v8

- **Seven superseding rows:**
  - `b79075726afc`, `8249ff54def0`, `b16a436c173c`, `7b26b81a816c`, `779af6b9331f` and `56477ddb2f6c` retire the six frozen Pc-Q rows;
  - `668ef0932b0f` retires status row `56af72d137a7`.
- **The archive.** The frozen run is in `loro/_superseded/pcq_frozen_v6/`. Each archived `pred_scored.npz` has the sha256 listed in the counted record.
- **Frozen figures recorded:** scored Tw cells above 45 °C are R4 417, R5 217, R6 723, and 0 in R1–R3.

## 5. Pending: checks to run when the re-run ends

1. **The real-data stability check.** `hydromet_r3_pcq_stability_check.py --register` (`0a1466456c2fef5e…`, pinned) must give:
   - (a) a maximum |stable − frozen| of 0 on the stable prefixes;
   - (b) 0 integrator outputs and 0 final `tw`/`d7` cells outside [0, 45] °C or non-finite;
   - (c) the frozen code failing in at least one fold;
   - a module sha256 equal to the pin.
2. **The re-marked rows.** `hydromet_r3_rows_counted_v2.py --entry-row b8906e315273 --stability-row <row>`. Its refusals cover:
   - the C1 row and the stamps;
   - a current entry row with its file;
   - a passing stability row under the same entry;
   - `56af72d137a7` being superseded;
   - exactly one current `pcq.<fold>_s0` per fold under v8;
   - the `integrator.json` and `stability_diag.json` artefacts;
   - a non-empty Q̂ sha256 equal to C1's.

   Its status row must list exactly the six new rows.
3. **Donors.** Compare the new `pc_info` (candidates, donors, median calibration NSE) with the archived run's, and read the calibration calls' `rows_k_over_limit` in `stability_diag.json`.

## 6. Can another arm run away on the England test inputs? (static analysis; no England value read)

| Arm | Recursion | Can it run away? | Evidence |
|---|---|---|---|
| Pc (core A) | Tw[t] = max((1−a3)·Tw[t−1] + b[t], 0), a3 ∈ (0, 1) | **No.** A contraction, bounded by max(Tw0, max b/a3) | US LORO-dev max 35.7 °C over 3,005 site series |
| **C1-B** (core B, frozen explicit) | Tw[t] = max((1−k)·Tw[t−1] + b·g, 0), with g = θ^−a4 and k = a3·g. The diel amplitude is also multiplied by g | **Cannot be excluded** | See below |
| Free head B | GRU, states in (−1, 1), output ×10 | **No** | \|Tw\| ≤ 10·(Σ\|W_out\| + \|b\|) = 40.5–43.9 °C per fold, for **any** input |
| R-TDc | LSTM on inputs standardised and clipped to ±10 | **No** amplifying recursion | Bounded states; finite heads |
| G1c, G2c, G1c-Ta | Tree ensembles | **No** | Bounded leaf sums; G2c's Te is clamped to TE_RANGE |
| C2 | Convex stack | **Inherits C1-B** | — |

**Why C1-B cannot be excluded.** The US measurement covers all six folds' fit, early-stopping and scored sites, on every predicted day:
- max k = **1.93**, and **0** sites with k > 2;
- learned a4 up to 1.22;
- θ reaching the 1e-3 floor.

England θ comes from the US-trained Q̂ on ERA5-Land and GB statics, and is unknown. At θ = 1e-3 with a4 = 1.215, g = 4,416 (computed at the `date` 16:33:18).

**Recommendation, for the lead's ruling before any England number.**
- **An inputs-only audit.** Before the K3 or test look, compute k for every England site-day from C1-B's final parameters and the England Q̂, together with an amplitude and prediction range check. No England label is needed.
- **Or adopt the stable step for C1-B and C2.** It is bitwise identical to the frozen step wherever k ≤ 2, which covers every US LORO-dev cell measured above. So adopting it would change no US result, and only alters a step that would otherwise run away.
