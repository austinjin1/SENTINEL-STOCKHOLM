# M6 SENTINEL-Hydro, round 3: deviations and records, entry 02 (2026-12-07, code-pin v3)

**Written by** the M6 workstream agent (AI-assisted). Append-only.

**Context:**
- Entry 01 is stamped with the lead's K1 ruling (row `17dbf830c768`).
- This entry records what code-pin v3 changes, under:
  - that ruling;
  - the independent review of v2 (`docs/preregistration/reviews/hydromet_r3_codepin_v2_review_20261207.md`, PASS WITH FIXES);
  - the lead's rulings on that review.
- No claim rule, test block, estimand, comparator or committed effect changes.

## D8. The one fix for c1_B (ruling R2): CUDA graphs of the frozen integrators

- **What `sentinel/hydromet_sota/r3/fast.py` does:**
  - `torch.cuda.make_graphed_callables` captures the **frozen** `air2stream_simulate` / `air2stream_q_simulate`, forward and backward. Their code runs unchanged at capture.
  - The training step replays one forward graph and one backward graph instead of about 730 × 10 element-wise kernels.
- **The one host-side step:** the frozen line `torch.as_tensor(np.asarray(doy, float), …)` is a host-to-device copy, which a graph cannot capture.
  - The wrapper performs exactly that conversion outside the graph.
  - During capture only, the frozen module's `np.asarray` returns an on-device tensor unchanged. DOY values are integers, exact in float32.
- **What does not change:** the encoder's attribute noise stays eager on the same random stream; the model and the loss are unchanged. Prediction (no gradients) runs the eager frozen function.
- **Equivalence:**
  - The replayed kernels are the eager kernels.
  - `tests/test_hydromet_r3_fast.py` passes at capture and at replay, configurations A and B. The GPU part takes a card through the lock helper.
  - `scripts/eval/hydromet_r3_fast_equivalence.py` checks the training shape: 730 days × 256.
  - A synthetic development benchmark at 256 × 730, configuration B: loss and every gradient identical (relative difference 0); 0.062 s/step graphed against 0.555 s/step eager.
- **Why not `torch.compile`:** it cannot run on these cards.
  - Triton 3.3's bundled ptxas (CUDA 12.4) emits kernel images that driver 470.256 (CUDA 11.4) rejects ("device kernel image is invalid").
  - The machine's CUDA 11.2 ptxas cannot parse Triton 3.3's PTX.
  - The shared `~/.triton/cache` was left untouched; the probes used private cache directories under `$SENTINEL_RUNS/hydromet/round3/`.

## D9. The K1 attempt-3 smoke is a new file; the v2 smoke script is unchanged

- `scripts/train/hydromet_r3_k1_smoke_attempt3.py` runs c1_B with the fix and free_head_B. It writes `smoke/k1_smoke_attempt3.json` with the attempt history and the ruling row.
- An edit to the v2-pinned smoke script was reverted byte-for-byte before any job verified v2.

## D10. Pc: one load for several folds; fold R1 under v2

- `scripts/train/hydromet_r3_loro_pc_multi.py` loads the pool once, takes the GPU after loading, and runs the remaining folds. Fits, outputs, run directories and rows are the same as the v2 runner's.
- **Fold R1** ran under v2 with the single-fold runner (ruling R4). Its loop was stopped before R2, so that no R3 or R4 row would exist under v2 (review F1).
- R1's fit, early-stopping and scored sets are identical under the F1 fix, so its row stands.

## D11. R-TDc in the common schema (amendment §6)

- **Code:** `r3/rtd.py` and `scripts/train/hydromet_r3_loro_rtd.py`.
- **Unchanged from round 2:** the frozen `gso_mt` trainer, network, loss, criterion and resume logic, with `rtd.yaml` "fixed" (grab share 0.5), the "published" ablation (no grab rows) and `common.yaml`.
- **Schema inputs:**
  - Dynamic (19): 11 site-cell forcing channels, 4 solar channels and the frozen DOY harmonics.
  - Static (40): the schema statics with C1's log1p.
  - Both standardised on the fold's FINAL fit sites × train block.
- **Rows:** the round-3 pool hygiene, with every DO label at a mixed-sensor site and every duplicated grab row removed. Folds come from `r3/loro.py`.
- **Smoke:** a CPU run (3 steps, nothing registered) completed.

## D12. Per-fold clean-stop Q̂ and θ (amendment §5.1 `core_B`; ruling R4; review F6)

- **Q̂:** `r3/schema_gbm.py` and `scripts/data/hydromet_r3_qhat.py`. The frozen `QStack.fit_oof(stop_on="fit_holdout")` is refitted inside each fold:
  - the round-2 discharge-input configuration;
  - the schema's G1 feature set;
  - the pool's log Q labels and the round-3 HUC4 groups.
  - No row of region k or of the early-stopping groups is fitted or stopped on.
- **θ for C1-B and the free head B:** built by the frozen `Air2StreamQ.set_qhat`, called as is (`schema_gbm.theta_from_qhat`): Q = max(exp(log Q̂) − 0.01, 1e-3), θ = Q / its per-location mean, non-finite θ → 1.
  - This is exactly Pc-Q's θ (parity) and is NaN-safe (`tests/test_hydromet_r3_predict.py`).
  - `r3.train.batch_tensors`' own θ path (exp without the offset) is not used by any v3 runner.

## D13. England daily QC (after M1's reseal, lead row `0942e7130464`), counts only

- 517 eligible train- and val-role stations (381 / 136) in 17 / 10 groups; 0 M1-test groups.
- 123,739 station-days from 382 stations.
- Rows of test-role, ineligible and M1-test stations are dropped right after parsing.
- The raw archive ends in 2023-09, before the T-E window.
- The forcing `combine` was already done: 668,899 rows, 450 cells, 0 missing.

## D14. Review F1 (High): every location takes the fold of its FINAL basin group

- **What was wrong:** the pool build gave a grab station the region of its basin-group label's first two digits, and a lever site that of its own HUC4. This split the merged FINAL group `0712` across R3 and R4: fold R4 trained on 82 of its grab stations, one of them 93 m from a scored site.
- **The rule now:** every location takes the fold that the fold file gives its FINAL basin group (`fold_of` × `sonde_split.json` `basin_group`; the build refuses if any group straddles folds).
- **Pool rebuilt:** see D23 for counts and fold sets. The superseded tables are archived in `processed/hydromet_r3_pool/superseded_*_F1/`.
- **Rows:** no fold-R3 or fold-R4 row was ever written under v2, so nothing needs superseding.

## D15. Review F7: the mixed-sensor scan reads the train block only

- The DO mixed-sensor scan now filters the date inside the scan to the split's train block, 2007-10-01 to 2021-09-30. The earlier builds read series ids on every date, val block included.
- The first F7 attempt used the frame's dates, which start at 2005-10-01 (two years of forcing spin-up). It was corrected before any use.
- The final count is recorded in D23.

## D16. Review F3: K1 is enforced in code

- `r3/gates.py` refuses:
  - C1-A, always (ruling R1);
  - every non-candidate, the free head A included;
  - c1_B and free_head_B unless `smoke/k1_smoke_attempt3.json` records their pass and cites row `17dbf830c768`.
- Every neural runner calls it: `hydromet_r3_loro.py` (which can no longer run anything) and `hydromet_r3_loro_b.py`.
- Test: `tests/test_hydromet_r3_gates.py`.
- The six queued `c1 A` jobs were deleted (`launch/q_loro_s0.txt.deleted_F3`).

## D17. Review F5: both neural arms are predicted the way they are trained

- `r3/predict.py`: 730-day windows; each day is predicted once, by the window in whose last 365 days it falls. The first 365 days of the frame have no prediction, as with R-TDc's 365-day sequences.
- **Both** C1-B and the free head B are predicted this way, for early stopping and for the saved predictions. One protocol for the candidate and its ablation.
- (The review judged C1's full rollout acceptable on its own. Using one shared protocol removes the question.)
- Test: `tests/test_hydromet_r3_predict.py`.

## D18. Review F2: the code-pin closure includes function-level imports

- The entry pins the union of two closures:
  - the runtime import closure;
  - an AST walk over every listed source file that follows imports at any level, function-level ones included, with each package `__init__.py` on the way.
- That gives 73 sentinel modules, including the six the review named (`gso_mt/runner.py`, `models/hydromet/runner.py`, `models/sonde/{runner,common}.py`, `models/baselines/{__init__,sonde_baselines}.py`).

## D19. Review F4: the K2 scorer

- `r3/k2.py` and `scripts/eval/hydromet_r3_k2.py`:
  - per fold, the cells where the observation and **every** compared model are finite;
  - the 60-day rule applied after the intersection;
  - six folds pooled, with the same cells and the same Var(observation) for every model;
  - 0 provisional cells asserted;
  - the stop rule's strict decision, with the better R-TDc form standing for R-TDc.
- Test: `tests/test_hydromet_r3_k2.py`. It runs only when every model has all six folds.

## D20. Review lows, F8–F14

- **F8:** the runtime guard also refuses `processed/uk_ea_ecology` (built from `raw/uk_ea/wq`). Tested.
- **F9:** `scripts/eval/hydromet_r3_uk_ea_io_audit.py` runs the fit path's loads and imports under `strace -f`. It checks every file the process tree opens, C++ readers included, and every imported module. The text search (row `40b1b43258da`) stands beside it as "no textual reference".
- **F10:** the DO head of C1-B and of the free head B, as amendment §5.1 defines it. The frozen `WeightedDOSatRatio` runs over the arm's Tw; its monthly ratio is fitted on the fold's training DO rows (fit and early-stopping sites, the frozen contract). The outputs are saved as `do_mean` / `do_min`; the DO cells are descriptive.
- **F11:** a step with a non-finite loss or gradient is skipped and counted; more than 10 % of an epoch stops the run.
- **F12:** the runners verify their entry again after the wait for a GPU.
- **F13:** the Pc K4 ledger counts a fold from its start.
- **F14 (A4):**
  - 2,662 of 237,770 grab temperature rows have no time. C1 and the free head cannot place them on the diel cycle, and R-TDc's observation operator needs the hour too.
  - The GBM references will be offered them with missing hour features, as in round 2.
  - The solar channels use arch-v2 `elev_m`, as the review notes (effect ≤ 2e-5 per metre).

## D21. Review F7 (record): the earlier mixed-sensor flags

- Under the v2 pool, the 8 flags included one site decided only by val-block metadata (05536356) and two decided only by pre-train-block metadata (12510500, 301124081395901).
- No value was read: only series ids.
- K1 attempt 2 and Pc fold R1 used that pool. Neither involves DO. Pc's DO ratio for fold R1 is a descriptive cell.

## D22. Pre-review rows under v2

- Only Pc fold R1 (if it registers). It is unaffected by every finding, apart from F4's K2 scorer, which needs no re-fit.

## D23. The rebuilt pool (F1 and F7), checked against the review's simulation

- `processed/hydromet_r3_pool/locations.parquet` (`8f2dde377151…`) keeps 5,313 locations, in the same order as before.
- **109 locations change region:** exactly the review's count.
- **Fold sets (fit / early-stopping / scored):**

  | Fold | Before | After | Identical |
  |---|---|---|---|
  | R1 | — | — | yes, all three sets |
  | R2 | — | — | yes, all three sets |
  | R5 | — | — | yes, all three sets |
  | R6 | — | — | yes, all three sets |
  | R3 | fit 4,085 | fit 4,194 | early-stopping and scored sets identical |
  | R4 | fit 4,059, early-stopping 249 | fit 3,924, early-stopping 257 | scored set identical |

  Every figure equals the review's simulation.
- **Mixed-sensor DO sites:** 5 under the train-block scan (the review's re-derivation), down from 8.
