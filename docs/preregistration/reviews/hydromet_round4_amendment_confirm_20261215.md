# Confirmation: M6 SENTINEL-Hydro round-4 amendment (before the lead's stamp)

**Reviewer:** the independent review agent (AI) who wrote `hydromet_round4_plan_review_20261215.md` and
`hydromet_round4_plan_recheck_20261215.md`. This is a read-only check, and this file is the only one written.
**Date:** 2026-12-14, evening EST (file dated 20261215 as instructed).
**Object:** `docs/preregistration/hydromet_round4_amendment.md`, 726 lines, sha256
`5e49a4c67efadbbad87486525bb91ad3abfe062023381f8d33937538c71b8b7f`. Its §2A is byte-identical to the plan's (plan sha
`2edcade0…c7c270c7` at the time of this check).

**Rules kept:**
- No England file and no U-1 or U-2 label was opened.
- No GPU was used. CPU work ran at `nice 15` with 4 threads.
- No registry row was written. The registry held 105,354 lines before and after my checks.
- My tests of the S4 guard ran either against the real registry read-only, or inside a scratch process in which
  `read_registry` was replaced by an in-memory list.

---

## Verdict: **CONFIRMED, with three minor items for the stamp text (none blocks the stamp)**

F-1 to F-6 are implemented, with one small residual on F-6 (pin v5 is not listed in §8). The S2 numbers, m and the
bar match the registered rows to full precision, and δ_G1c ≈ 0 is genuine. Pins v4 and v5 hash-match. The S4 runner
refuses without a lead release row, and the gate script refuses a mismatched `--m`. No S4 number exists, and no
England or U-1 label was read. The R-SDc step count is arithmetically correct and faithful to the paper.

---

## (1) F-1 to F-6

| Item | Required (re-check) | Amendment | Status |
|---|---|---|---|
| F-1 | X-KNN seeds 1–2 in Stage K; say that the U-1 X-KNN veto overrides G-S (iv)'s route | §5 Stage K lists X-KNN seeds 1–2 ("re-check F-1"). §5 G-S (iv) note: "the U-1 veto cancels that route … stricter, not a lowered bar". §6 adds ≈ 40 core-h | **Done** |
| F-2 | One epoch definition, the paper's step count written | §4 (f): 216 × 2,192 = 473,472 windows; ⌈/48⌉ = 9,864; × 100 = **986,400 steps**, "never cut". `M6_round4_rsdc_fidelity.md:40-48` is corrected and states that the plan governs | **Done** |
| F-3 | U-1 predictions from the same Stage K fits, sealed before scoring; refit tolerance; ensemble definitions on U-1 | §5: every Stage K fit predicts U-1 in the same run; a pinned input-only loader "refuses every label column"; a sealed sha manifest plus a row before the single scoring. Seed-0 G1c/G2c/G1c-Ta refits must reproduce K2 to 1e-3 °C, or the refit replaces seed 0 for K2-R4 too (a deviation before scoring). R-TDc `model.pt` re-prediction must match to 1e-4. X-STACK on U-1 uses fold-k's cross-fitted weights unchanged; X-EW uses seed-matched G1c + Pc-Q | **Done** |
| F-4 | Name the seed-0 X-EW source; X-EW per endpoint in the pinned gate | §5 S2 names `diag_k2.json` `avg_g1c_pcq` / row `5f526a3f68f5`. `scripts/eval/hydromet_r4_gate_s.py` computes X-EW = (G1c + Pc-Q)/2 per endpoint on the gate's cells | **Done** |
| F-5 | Atomic writes; "done" means output plus info file; queue the L-4 check | `hydromet_r4_donor_phys.py:36-46` uses temp files and `os.replace`; `:77` and `:117` treat a job as done only when the output and its info file both exist. The lane queue now holds `check --register` (and the X-KNN input build) after `predict` | **Done** |
| F-6 | §8 lists v3 and the U-1 lock | §8 lists v3, v4 and the lock | **Done, residual:** pin **v5** (`7384c234bb57`, `e486b3a4…`, which adds `hydromet_r4_gate_s.py`) is in the header's "Machine-checked" note but not in §8 (**M-1**) |

## (2) S2 numbers, m, bar, and δ_G1c

**Registry rows (values as stored):**
- `09cfbfa34ba5` (`M6R4/s2`, x_stack): 0.10199455614789468, per endpoint 0.093617 / 0.110372.
- `5f526a3f68f5` (`M6R4/diag_k2`, avg_g1c_pcq): 0.10096147151395748.
- `5702be851bf9` (`M6R4/s2`, g1c_nested_sel): 0.10319632896706443.
- `f132a1ed55c7` (K2 G1c): 0.1031963289670644.

Both S2 rows carry record sha `46a498ac…eed3`, and the record file on disk hashes to that value. They ran under entry
v3 (`b9cdfd85dcfd`); S2 started at 20:26 EST (lane log), before v4 was registered at 20:28. `hydromet_r4_stack_s2.py`
is unchanged in v4 and v5.

**Arithmetic:**
- δ_G1c = 2.7756e-17, so m = max(0.02, δ/J) = **0.02**.
- min(X-STACK, X-EW) = 0.10096147151, and (1 − 0.02) × 0.10096147151 = **0.0989422420837**. The header's 0.09894224
  matches.
- The gate script's `margin_from_s2()` returns m = 0.02 from rows `5702be851bf9` and `f132a1ed55c7` (scratch run).

**Is δ_G1c ≈ 0 real? Yes.**
- The S2 record's `g1c_nested_selection.choice` is identical in all six outer folds: `temp_c_mean` direct_1000 and
  `temp_c_7dadm` derived_1000_0.25. These are the same choices as the all-six-fold selection.
- The choice is stable because the winner's margin on all folds is clear: `temp_c_mean` 0.095884 against 0.097966
  (direct_3000), and `temp_c_7dadm` 0.110509 against 0.112128 (derived_3000_0.25). That is about 2.2 % and 1.5 %.
- So the nested G1c predictions are the K2 G1c predictions, and the 1e-17 difference is floating-point summation order.

**Two readings for the record:**
- δ_G1c measures only the 9-candidate grid choice. It cannot measure the design-level adaptivity (R4-A was conceived
  from the LORO-dev diagnosis). That is covered only by the 2 % floor, the U-1 veto and the England look, which is the
  intended structure.
- S2 shows X-STACK (0.10199) **worse** than X-EW (0.10096). This is exactly the case review C-1 anticipated. Without
  X-EW, a candidate between 0.10096 and 0.10199 would have passed while losing to a parameter-free average.

**M-2 (minor; a sentence in §5).** The header fixes "G-S (i): J_T^nest ≤ 0.09894224", which is a number on the
**K2 cells**. The pinned gate script instead recomputes the bar as (1 − m) × min(X-STACK, X-EW) on the intersection of
the K2 models' finite cells **and** the S4 arms' finite cells (`hydromet_r4_gate_s.py:118-123, 172`). If R4-A or X-KNN
is non-finite on any K2 cell, the two numbers differ. Either rule is defensible (the script's keeps every compared
number on the same cells), but the stamped text must say which governs. Suggested wording: "the script's bar on the G-S
cells governs; the record reports whether those cells equal the K2 cells and the bar recomputed there beside
0.09894224."

## (3) Pins v4 and v5, and the two guards

**Hashes.**
- v4: 106 files; every hash matches. Row `5d358a8b9be9`, entry sha `34bcf385…3b2a`, supersedes `b9cdfd85dcfd`.
  - Relative to v3 it adds the re-check record, `scripts/train/hydromet_r4_pigbm.py`, `scripts/train/hydromet_r4_xknn.py`,
    `sentinel/hydromet_sota/r4/pigbm.py` and `tests/test_hydromet_r4_pigbm.py` (4 tests).
  - It changes only `scripts/train/hydromet_r4_donor_phys.py` (F-5), and removes nothing.
- v5: 107 files; every hash matches. Row `7384c234bb57`, entry sha `e486b3a4…c5ad6`, supersedes `5d358a8b9be9`.
  - It adds only `scripts/eval/hydromet_r4_gate_s.py` and changes no v4 file.
- Both rows have `pre_review = true` and registration script sha `e08d3953…`.

**S4 runner guard (`hydromet_r4_pigbm.py:46-57, 72-73`).** `stamped()` runs right after `verify_entry` and before any
data load. Results:
- Run from the repo, read-only: `--stamp-row 000000000000` gives "stamp row … not found: S4 waits for the lead's
  amendment stamp", and `--stamp-row 9d7a1c5334f5` (a non-lead row) gives "is not a lead stamp". Nothing was written
  (registry unchanged; no `round4/loro/` directory).
- Scratch, with an in-memory registry: a row with `written_by: "m6"` is refused, and a row with
  `written_by: "lead", releases: ["M6R4/S4"]` is accepted. But a row with `written_by: "lead", releases: "not M6R4/S4 yet"`
  is **also accepted**: when `releases` is a string, `"M6R4/S4" in releases` is a substring test.

**M-3 (low; harden before the stamp row is written, or write that row with `releases` as a list).**
- Require `releases` to be a list containing exactly "M6R4/S4".
- Tie the stamp row to this amendment: require `extra.amendment_sha256 == 5e49a4c6…` (or the stamped file's sha).
- `entry_sha` is passed to `stamped()` but not used.

`written_by` is a self-declared field, so this guard enforces a convention, not access control. That is acceptable,
since the stamp procedure is the real control, but it should not be read as more.

**Gate script `--m` guard (`hydromet_r4_gate_s.py:76-79`).** It refuses when |m − `--m`| > 1e-12, with m from the
unsuperseded S2 and K2 rows. Scratch check: 0.02 is accepted; 0.019 and 0.0200000001 are refused. It also calls
`stamped()` first, so it cannot run without the release row. It refuses to rewrite its record (`:200`). It checks every
K2 input against the K2 manifest sha (`:105-107`) and hashes the S4 prediction files into its record. The four criteria
match amendment §5: promotion = (i) ∧ (ii) ∧ (iii); (iv) only controls physics wording, and the record notes that U-1
makes (iv) hard.

## (4) No S4 number; no England or U-1 label read

**No S4 number.**
- `$RUNS/hydromet/round4/` holds only `diag/`, `s2/`, `launch/` and `donor_phys/`. There is no `loro/` directory, so no
  S4 prediction file exists.
- `donor_phys/` and `/shared/data03/…/donor_phys/` are empty: the R1 calibration started at 20:33 and had not finished
  when I checked.
- Registry, current rows: `M6R4/diag_k2` 89, `M6R4/s2` 2, `M6R4/u1_lock` 1, `hydromet_round4/code_pins` 5. There is
  no S4, pigbm, x_knn, gate-S or donor_phys row.

**No England or U-1 label read.**
- None of the round-4 modules or scripts (`sentinel/hydromet_sota/r4/*`, `scripts/{train,eval}/hydromet_r4_*`)
  references `ea_wq`, `uk_ea`, `ea_data`, `ea_split`, the U-1 lock or a site role.
- The pool they load is train-role rows × train block only (`r3/refs.py:44-47`).
- The U-1 lock was verified keys-only in the re-check, and no U-1 loader exists yet (amendment §5: "written and
  reviewed before Stage K").
- The X-KNN climatology (`r4/pigbm.py:77-125`) reads only fold-k calibration donors' train-block labels. It applies the
  same (k, j) exclusion as the donor series, and `tests/test_hydromet_r4_pigbm.py::test_x_knn_nested_exclusion`
  covers it.

**Observation (not an S4 or label issue).**
- The lane log records "start job 1 (load1 68.71)" for S2 `--register` at 20:26:14, which is above the start-below-60
  rule.
- `r4_lane.sh` reads load1 once for its decision and again for its log line, so a decision made below 60 can log a
  higher value. That makes the log unable to show compliance.
- Log the value the decision used. This changes no number.

## (5) R-SDc step count and GPU budget

**Step count: faithful.** These quantities are from the paper (OSTI accepted manuscript, §2.3.2), which I read in the
review:
- 300 basins in 10 folds of 30, so 270 training basins per fold;
- "approximately 20 % of the training basins" held for internal validation, leaving 216;
- training period 2011–2016, which is 6 × 365 + 2 leap days = **2,192** days;
- 365-day windows, each predicting one day;
- batch 48; 100 epochs.

216 × 2,192 = 473,472 windows. 473,472 / 48 = 9,864 exactly. × 100 = **986,400** steps per fold and seed. The
amendment correctly calls this an upper bound: observation gaps would make the paper's true count lower, and it is
replaced only if the ORNL code or data gives the actual count, through a deviations entry before the fit.

**GPU budget: stated honestly, without a number.** The amendment says "from a timing smoke run; above 18 [GPU-h] the
lead decides, and the step count is never cut". My order-of-magnitude estimate, not a measurement:
- 18 runs (6 folds × 3 seeds) × 986,400 steps of a 2 × 64 LSTM over 365-step sequences at batch 48;
- at about 2–5 ms per step, that is about 0.5–1.4 h per run and **about 10–25 GPU-h in all**;
- so the 18 GPU-h decision point is likely to be reached.

Runs over 2 h must be split. **M-4 (note for the R-SDc code, before Stage K):** the R-SDc runner should carry a test
that a resumed run reproduces an uninterrupted one. That means saving and restoring the optimiser, RNG and
window-sampler states (the resume lesson from other workstreams).

## Items for the stamp text

| # | Severity | Item |
|---|---|---|
| M-1 | Low | §8: add pin v5 (`7384c234bb57`, `e486b3a4…`, `hydromet_r4_gate_s.py`) |
| M-2 | Low | §5: state that the gate script's bar on the G-S cells governs, and that the record reports the cell equality and the recomputed bar beside 0.09894224 |
| M-3 | Low | The S4 stamp row should carry `releases` as a list (`["M6R4/S4"]`) and the amendment sha; harden `stamped()` (exact list membership, amendment sha check) when convenient |
| M-4 | Note | R-SDc resume-equivalence test before Stage K |
| — | Note | Lane log should record the load value the start decision used |

**Verdict: CONFIRMED.** The amendment may be stamped. M-1 and M-2 should be added to the stamped text, and M-3 can be
handled by writing the stamp row with a list-valued `releases`.
