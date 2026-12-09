# M6 SENTINEL-Hydro, round 3: deviations and records, entry 09 (2026-12-08)

**Written by** the M6 workstream agent (AI-assisted). Append-only.

**Context:**
- Entry 08 is stamped: row `5523b9d09aa0`. The lead's first stamp, `3ead977ddd6e`, used the wrong experiment key and is superseded; the content is identical.
- Code-pins v8 and v9 are stamped (row `770aecdb62b7`), on the verification of v8 post-run and v9:
  - the lead's reviewer: `reviews/hydromet_r3_codepin_v8postrun_v9_verify_20261208.md`;
  - an independent second review: `reviews/hydromet_r3_codepin_v8postrun_v9_verify_20261208_second.md`, sha256 `903d880ec05835df39b134551e8cc115b1e109b332a3352e7084bbeaa77b6ee0`. Its verdict is PASS WITH FIXES, with no blocker for K2.

## D49. Erratum to entry 08, D45: proof 3's "graphed frozen" speed

Proof 3 (row `6f05216bffa0`) recorded seconds per step of 0.1276 (graphed stable), 0.7317 (graphed frozen) and 1.0222 (eager stable).

**The 0.7317 includes the one-off CUDA-graph capture.** The speed loop's warm-up passed the mode name `"graphed_frozen"`, but `step()` tests for `"frozen_graphed"` (`scripts/eval/hydromet_r3_fast_stable_equivalence.py`, lines 169 and 118, finding M4). So the warm-up ran the eager stable step, and the first timed frozen step captured the graph.

**What is unaffected:**
- The graphed stable figure, 0.1276, is valid: its warm-up used the right mode.
- No pass condition depends on the frozen figure.
- Proof 3's equivalence result is unchanged.

## D50. The second review of v8 post-run and v9, and what followed

**What it confirmed:**
- every v8 and v9 hash, with each entry its predecessor plus additions;
- the stable step in Pc-Q's calibration and prediction;
- 0 re-run cells outside [0, 45] °C, against 9,514 in the frozen archive;
- identical donor counts and Q̂ hashes;
- the archive against the old status record;
- the logic of `rows_counted_v3`;
- that proof 1's k_max of 1.506 covers exactly the scored and early-stopping cells, while the ruling's 1.93 includes fit sites;
- that queue worker v3 stops strictly above 80;
- 12 tests passed.

**Findings and their dispositions:**
- **H1, C1-B's diel amplitude is unbounded at low θ:** the lead's ruling **E-1** (row `94e23d91c498`). See D54.
- **H2, `fast_integrators` silently replaces `installed()`:** the lead's **C-2**, fixed in v12 with a test, before any training that wraps the pinned runner.
- **M3, K2's inputs:** the lead's ruling **M3** (row `4e18950ca118`), option (b). See D53.
- **M4, proof 3's speed:** D49.

## D51. Code-pin v10 (finding C-1)

The lead conditioned the re-mark row `7f93856f7d8e` on `rows_counted_v3.py` being pinned before K2.

**v10.** Row **`1eed60329efc`**, written 2026-12-08T18:44:24-05:00. `docs/preregistration/hydromet_round3_code_pins_v10.json`, sha256 `18ff2700c7e78e61506369892bbea522f0b7956633a56bef1c273adc575a4b82`, 188 files.
- It is v9 plus exactly `scripts/eval/hydromet_r3_rows_counted_v3.py`, at sha256 `ce613904101003b29130033bbea31bb825efdaaa3b25ae8d567f976921796ee7`.
- The registration script refuses any other addition.
- Following the lead's "NOTHING else", it does not pin itself: `scripts/data/hydromet_r3_code_pins_v10.py`, sha256 `bc5efd02c08048c9a9f96fec3d9bd8adaf1da1f91b7760edad644df9b0e99ed1`, is recorded in the entry and the row.
- **Safe point.** The first attempt refused because another agent's read-only `k2_ready` check was younger than 120 s. Registration went ahead once it had ended.
- v10 passed its verification and is stamped (row `cf770f934377`).

## D52. The K2 waiters

**`k2_waiter_v2` was stopped** (PID 1542170) at 18:48:16 EST, on ruling M3. With v10 stamped it could otherwise have run K2 as soon as the GBM selections were registered, before the manifest existed. K2 has never run.

**The old waiters are disabled.** At 19:01 EST, on the conditions of the v11 stamp:
- `launch/k2_waiter.sh` and `launch/k2_waiter_v2.sh` were set to 0444;
- their sha256 are unchanged (`aa1b3956e6bade00e12c…`, `f7491b0794e4ae2822a8…`), so the v8 pins hold.

K2 runs only through `launch/k2_waiter_v3.sh` and `scripts/eval/hydromet_r3_k2_guarded.py`. The scorer is never run by hand.

## D53. Ruling M3: K2's input manifest, code-pin v11

**The ruling.** Row `4e18950ca118`, `docs/preregistration/hydromet_round3_lead_ruling_m3_k2_manifest_20261208.md`:
- a manifest of the 54 K2 inputs;
- checks against the recorded hashes;
- late-write flags, reported to the lead before K2;
- enforcement: K2 refuses unless every input matches;
- all of it in v11, with tests that fail on v10.

**The code.**
- `sentinel/hydromet_sota/r3/k2_manifest.py`. Per input it records:
  - the sha256, size and mtime;
  - the trace rows: the current `es_J_T` row `<model>.<fold>_s0`, or the variant's selection rows for G1c, G2c and G1c-Ta;
  - their code-pin entries;
  - the mtime against the earliest trace row's time.
- It flags:
  - **late writes**, more than 60 s after the row (every runner writes its predictions before it logs the row);
  - **mismatches** with the counted-rows records' hashes (C1-B, free head B, Pc-Q);
  - **absent** recorded hashes, failing closed (reviewer's note 1);
  - **untraced** files;
  - **missing** files.
- `gate_problems` (reviewer's note 2) requires:
  - exactly one current manifest row, value 0, `all_ok`, verified under the entry K2 verifies, with an intact record;
  - every input byte-identical to the manifest.
- **The scripts:**
  - `scripts/eval/hydromet_r3_k2_manifest.py` builds the manifest once, after all 54 inputs exist;
  - `scripts/eval/hydromet_r3_k2_ready_v2.py` runs the pinned `k2_ready` checks plus the gate;
  - `scripts/eval/hydromet_r3_k2_guarded.py` checks the gate right before the pinned scorer, then every input again after it;
  - `launch/k2_waiter_v3.sh` drives the three.
- **Reviewer's note 3.** The pinned `gbm_select.py` writes `pred_scored.npz` even without `--register`.
  - `scripts/eval/hydromet_r3_gbm_select_v2.py` writes only with `--register` and refuses to overwrite.
  - The three `select` lines were taken off the CPU queue at 18:52:27 EST, before any selection ran; no `selection.json` exists.
  - They were put back after the workers switched to `launch/cpu_queue_worker_v4.sh` at 18:55:53 EST. v4 is v3 with `select` lines running v2. Each worker took over its running fit.
- **Tests:** `tests/test_hydromet_r3_k2_manifest.py`, 10 pass. They cover the three notes and the tampered, missing, late and untraced cases.

**Live checks before registration:**
- `k2_ready_v2` exited 1, with "0 current manifest rows (exactly 1 required)".
- A read-only preview on the 36 inputs that existed was `all_ok`:
  - 0 late (largest mtime minus row time: +0.216 s);
  - 18 of 18 recorded hashes matching.

**v11.** Row **`b8caf5ff09c0`**, written 2026-12-08T18:55:40-05:00. sha256 `4020a8bbcc47be9ffa9cf46379cc5c0f4c788dd3274c20823034b6543eb55837`, 197 files: v10 plus the 9 files above, the ruling document among them. Its registration script, `scripts/data/hydromet_r3_code_pins_v11.py` (sha256 `5e326ca69bcd346636a49bca4e233c0dc11dae75f4cbf8b150c28bdd95497c38`), is recorded, not pinned, as in v10.

**Stamp and conditions.** v10 and v11 passed their verification (`reviews/hydromet_r3_codepin_v11_verify_20261208.md`). v11 is stamped (row `80b5e0d24669`), with these conditions:
- K2 runs only through `k2_waiter_v3` and `k2_guarded`; the old waiters are disabled (D52).
- `k2_waiter_v3` starts only after the three GBM selections are registered. The selection guards in the manifest builder, `k2_waiter_v3` and `k2_ready` look for `hydromet_r3_gbm_select.py`, so they cannot see `gbm_select_v2` running. That fails closed, but would raise a spurious flag. The name match is fixed in v12.
- A flagged manifest stops K2 and goes to the lead. No manifest is ever moved by hand.

**The order from here:** the three selections, run by `gbm_select_v2` through the v4 workers; then the manifest; then `k2_waiter_v3`; then K2 through `k2_guarded`.

## D54. Ruling E-1: C1-B's diel amplitude (England only)

**The ruling.** Row `94e23d91c498`, `docs/preregistration/hydromet_round3_lead_ruling_e1_amplitude_20261208.md`.
- `DielHead` multiplies the amplitude by θ^−a4 (`r3/a2s.py`), which gives d7 of about 2,559 °C at θ = 10⁻³.
- **No England number from C1-B or C2** until an amplitude guard is coded, verified and stamped.
- The guard must:
  - be set from US development data only;
  - be bitwise-neutral on every US development prediction;
  - apply identically across arms;
  - pass a d7 and Tw range test at θ = 10⁻³ against a US-derived physical bound;
  - be disclosed in the England label.
- K2 and the US results are unaffected.

**The statistics.** `scripts/eval/hydromet_r3_e1_amplitude_stats.py`, sha256 `62be5eb5c6d0ec080b91bba4e77c1e0d7ee6f4ccb86d1a14da18a83981a88b11`. Its one `--register` run (PID 1578820) started at 18:46:52 EST and is waiting for a card with 10 GB free. It computes, on US development data only:
- θ^−a4, the base amplitude and the exact step's target E on the fit, early-stopping and scored cells;
- the predicted and observed maxima;
- the four candidate forms F1–F4, each with a bitwise-neutrality verdict.

**Reviewer's note 4 on that script.** Version 1 writes its record even without `--register`.
- `scripts/eval/hydromet_r3_e1_amplitude_stats_v2.py` (sha256 `91274b5dd60eae79249f99638ab8ae972770c964e9102050e1749bd98e4aa1b2`) writes only with `--register` and never overwrites.
- Version 1 was not edited in place: the running job hashes its own file when it writes its row. It will not be run again.

**Built into the guard** (reviewer's notes 1–3):
- the bitwise proof re-predicts all six folds with the guard installed, on GPU in float32 as registered, using the exact float32 cap;
- the d7 range test uses realistic US drange and cloud, against F3's observed US temp_c_max, and decides whether F1 needs F3;
- the guard sits on the one `DielHead` path that C1-B and C2 share; FreeHead passes no factor.

The proposal and the figures follow in entry 10.

## D55. Pending

- **v12:** the selection name-match fix, C-2, the full-pool runners and the E-1 guard.
- **The clip-share row** (entry 08, D39): its script is queued as a CPU-queue line.
- **The GBM folds and selections.**
- **K2.**
