# SENTINEL-Orbit: independent code review of the M2L/test look (amendment §6.6; O41)

- **Reviewer:** independent reviewer (AI-assisted).
- **Date:** 2026-12-14, 12:44 EST, from `date`.
- **Rules applied:**
  - the round-3 amendment §2, §3 and §6 (§6.6);
  - O24–O26 and O39–O44, O41 read in full;
  - the lead's rulings P1–P3 on the writer's readings, relayed by M2;
  - the M2S look it mirrors.

## Under review

| File | sha256 |
|---|---|
| `sentinel/models/orbit_v3/looks_l.py` | `e8c238a79c883a567cd24f6ec7c5e4a7d5f3ff350c5562e2aafb938bfa93eaa0` |
| `sentinel/models/orbit_v3/testl_rows.py` | `90077a6bd45504f9bc17bec64f7bce5e67052041c9d24790860f1238a5e27c0d` |
| `sentinel/models/orbit_v3/claims_l.py` | `2bca6b9c1014df2a3b411fde385ecdb95a10940b1ae80faf4c999a79d053141a` |
| `scripts/eval/orbitv3_test_l.py` | `e5b90a50c1dccdb0ae1296fa03c174243a976ef85b4d7ea0251465e33913613b` |
| `scripts/data/orbitv3_testL_history_index.py` | `b72cce732f836e9b354087111c5aef649d915e6ec36a435e91002c688c09fb29` |
| `tests/test_orbitv3_test_l.py` | `80ecc0f9265462047a8c9a15e49879fcc9403220ee9b02f5b5299506410db752` |

- **Tests:** **53 passed** in a scratch tree, with the real data and runs roots read-only, under the audit hook that refuses writes outside the scratchpad (0 refused).
- **Neither a candidate nor a FREEZE exists.**
- **What I read:** the full code, plus the dev_v6a functions it calls (`select`, `history_index`, `wqp_label_rules`), `atlas_data.AtlasSet` and `comparators.history_frame`.
- **Mutations:** 8 of my own, on a scratch copy.
- **The writer's validation exercise:** I read its logs (`m2l_look/*.log`).
- **What I did not do:** read any Test-L or test-role value, claim, write a FREEZE, registry row or pin, or use `--write`.

## Verdict: PASS WITH FIXES

**F-1 and F-2 are required before the candidate. F-4 is required for the disclosure text.**

Everything M2 asked me to check holds in the code:
- keys only before the claim;
- the go row and the FREEZE;
- the claim, seal, abort, run-once and E1 guards;
- the closure;
- Q1 and Q6;
- the draw-based primary estimand with B = 10,000;
- history members as dev_v6a, labels through the dev_v6a functions, the O42 sensitivity and V-3;
- the v1 zero-shot of Q7.

The fixes are a missing part of the stamp set (P3), the absence of a synthetic end-to-end test of the real-look path, and an inaccurate draft disclosure (P1).

## Findings

**F-1 (Medium; required before the candidate). Stamp-set gaps (P3).**
- **Not in `STAMPED_REQUIRED`:**
  - the draw review `reviews/orbit_r3_testL_draw_review_20261214.md`;
  - the M2L comparator review `reviews/orbit_r3_m2l_comparators_review_20261214.md`;
  - this look review.
- **No registry-row check for:**
  - the D3 copy pin `434c7a51058c`;
  - the D3 code-pin stamp `3933f7dfe43f`;
  - the m2l_comparators stamp `79fd5fea4b0b`;
  - the binding-MDE stamp row, once it exists.
- **Already checked by the code:**
  - the draw pin `01a9ceafe8f3` and the lock row `a30682101bb1` (`testl_rows.verify_draw`, by id, experiment and file shas);
  - the history-index pin (`read_index`);
  - the binding-MDE record file (it must be in `stamped_sha256` at its sha).
- **The design gap:** `looks_l` has no general mechanism for required registry rows. The go row's file map covers files only.
- **Fix:**
  1. A `REQUIRED_ROWS` map, {row id: experiment plus the `extra` shas it must name, or `written_by: lead` for stamps}, checked in `load_freeze` before the claim.
  2. Add the three review files to `STAMPED_REQUIRED`.
  3. List the row ids in the FREEZE, so the go row covers them.

**F-2 (Medium; required before the candidate). The real-look path has no synthetic end-to-end test.**
- The tests cover the functions and every refusal, but nothing runs `main` through claim → `load` → `extend_v6` → predict → seal → score on synthetic Test-L rows. M2S had such a test (`real_look_on_synthetic_test_rows_runs_once`).
- **Four of my mutants on that path survive:**

  | Mutant | Change |
  |---|---|
  | L_cap_none_real | The k = 10 cap dropped in the real look: `cap = None` |
  | L_drawn_all_real | Every labelled locked row marked "drawn" in the real look, instead of the O39 draw |
  | L_v3_off | `drop_null_dates` removed from `load` (the function itself is tested) |
  | L_selfmember | The "every history member is test-role" refusal removed |

- **Fix:** add a synthetic real-look test, with a draw subset of fewer rows than the labelled ones, a block over k, a null-date WQP result and a non-test member, that kills all four.

**F-3 (Low). A test that cannot fail on one comparator.**
- `test_no_label_when_natural_point_difference_not_negative_for_one_comparator` passes with `all` replaced by `any` in `natural_all_negative` (L_nat_any survived). Its fixture makes every natural difference non-negative, not just one.
- The code is correct.
- **Fix:** make only `gbm_viewA` non-negative.

**F-4 (Medium; for the P1 disclosure; required before the disclosure is written). History members carry spectra only, in both time directions.**
- **P1(a), the time rule.** It is exactly dev_v6a's `history_index`:
  - per (water body, role), members with |Δt| ≥ 3 days on **both sides** of the target date;
  - the 16 nearest, with the boundary day on the early side, then 16 by the seeded hash.
  - So members can be **later** than the target, as in dev_v6a. The look mirrors this, and it must be disclosed.
- **P1(b), self-exclusion.** A row is never its own member: `cand[mm != own]`, and |Δt| ≥ 3 excludes the same date. Its own label never enters its inputs.
- **No label enters any input at all.**
  - `AtlasSet` gives each member's ρ, λ, band mask, side, valid pixels, geometry, Δt in years and day of year (`atlas_data.py` 286–296). The target `y` passed to prediction is all-NaN (`predict_atlas`).
  - The history GBM's features (`comparators.history_frame`) are the members' ρ quantiles, and the history MDN reads the same frame. Neither reads a label.
- **P1(c), the same members for the comparators.** The history comparators receive the same members as Atlas, row by row: `predict_bundle` runs on `subtable(tab, rows)`, which keeps `h_idx` and `h_dt` and the full store.
- **The draft disclosure is inaccurate twice.** "History inputs may include earlier in-situ labels…" is wrong on "earlier" and on "labels". Suggested text: "History inputs may include the satellite spectra of other acquisitions of the same water body from the test period, earlier or later by at least 3 days (dev_v6a's rule); no in-situ label enters any input."
- **P1(d), not yet recorded.** The count of Test-L rows whose members include other locked Test-L rows is not in `build_index`'s record. It can be computed keys-only before the claim, from `history.member ∈ locked ids`. Add it, with the number of such links.

**F-5 (Low; information). Atlas parity margin and CPU non-reproducibility.**
- The worst CPU parity on the K2 cell is 1.96e-3 against the 2e-3 tolerance (u1i0).
- The writer's two CPU runs give different values for the same network and rows: u0i0 was 1.68e-3 in the 9-network run and 1.18e-3 in the 3-network run. So CPU predictions are not reproducible at the 1e-3 level.
- **The risk is procedural:** a CPU dry run can fail parity by chance. The real look has no parity gate, and its predictions are scored once, from the seal.
- **Recommendation:** run the dry run and the look on a GPU through the lock helper (never GPU 2), with deterministic settings, record the device in `predict.json`, and state it beside the results. Neither the label rule nor the estimand depends on this.

**F-6 (Information).** The extra label condition `n_dropped_nonfinite == 0` on both estimands (reading 6) is stricter than O41 Q6's text. It mirrors `orbit_v2.claims.family`. It can only withhold a label, so the lead should confirm it.

## The requested checks

1. **Nothing reads a Test-L value before the open claim.**
   - `prepare` uses only:
     - the draw script's `locked_keys` (the lock's `KEY_COLS`);
     - `devv6a.aquacorr_keys` (`AQ_KEY_COLS`: ids, site, coordinates, dates, sensor, QC, region, source, MGRS tile and the `*_n_same_day` counts);
     - the Test-S keys, the WQP station table, and the WQP (site, date, characteristic) keys.
   - `load` starts with `require_open_claim`, then the gate `check_rows`, before any value read. Spectra, AquaCorr labels, WQP results and Rubin means are read only after that.
2. **The go row and the FREEZE (O41 Q11).**
   - Only `FREEZE_orbit_L.json` is accepted, with status FROZEN, equal to the candidate apart from the AUTH keys.
   - Also checked: the split, the lock and draw entries, the stamp set (read-only and at its sha, but see F-1), the round-3 stamp, `binding_status` re-derived, the closure hash, and the lead's `m2l_look_go` row naming the FREEZE sha and every stamped file at its current sha.
   - `claim` needs the go row again for a real claim (mutant L_go_off killed).
3. **Claim, seal, abort, run-once and E1.**
   - The claim is refused if the registry holds rows, a marker exists or the folder is non-empty. The marker is O_EXCL and 0444, bound to pid and host.
   - Sealing needs the R-17, Q1 and v1zs columns and is written once. `check_sealed` detects modified or extra files.
   - Any BaseException inside the claim calls `mark_aborted`. Re-scoring is refused.
   - E1 is `Registration`: every value is validated before any write.
4. **The closure.** It is M2S's frozen set plus the orbit_v3 globs, the shared data modules, the K2 script, the stamped files and the Q11 set. The test checks that the look's static import closure lies inside it. The dynamically loaded files (draw script, K2 script) are covered. Artefacts are covered by sha.
5. **Q6.** Holm with divisor 2 over the confirmatory primary IUT p-values (p counted only if every primary point difference favours Atlas); the per-seed rule on the primary estimand; the natural difference < 0 against **every** claim comparator, a missing pair failing; confirmatory under the re-derived §6.5 status (L_div1 killed; but see F-3).
6. **Q1.** chl-a = the 6 bundle comparators + Hanly; Secchi = the same + Rubin. `sealed_columns` refuses any other set.
7. **The primary estimand.** In the real look the rows are the O39 draw's (`prepared.drawn`, re-derived and byte-checked), labelled, with no replacement (duplicates refused), k ≤ 10 per block (`check_primary_cap`). B = 10,000, and any other B is refused in the real look. **P2 confirmed:** the cap is skipped and every row counts as drawn only when `dry` (see F-2 for the missing real-path test).
8. **Q3, history members.** `member_mask` is dev_v6a's pool with role test:
   - QC, US conus, not buffer-excluded, dated ≤ 2023;
   - GLORIA, the sonde 100 m and both Test-S rules applied unchanged;
   - S2 test-lake rows included as dev_v6a admits them;
   - `history_index` unchanged.

   The cross-role 100 m guard applies only to non-protected acquisitions in dev_v6a (`m["cross_role_test_100m_same_date"] = xr & ~protected`), so leaving it out for test-role members is exact.
9. **Labels.**
   - AquaCorr values go through `aquacorr_labels`, and WQP results through `read_wqp_results` + `wqp_label_rules` over the Q9 stations.
   - The WQP label applies if the row is a WQP site-date, else the AquaCorr label, as the dev_v6a builder does.
   - V-3: null-date WQP results are dropped before the merge, and counted (see F-2 for the test).
10. **The O42 sensitivity.** Rows are touched if:
    - their label is changed, added or lost by the merge; or
    - a same-target sample of their station and day was dropped.

    That union equals O42's definition, because any change requires a dropped own sample. "Without the merge" means no coordinates, which is valid: the merge needs coordinates, and nothing else in `wqp_label_rules` or `wqp_surface_samples` reads them. Descriptive, never a label.
11. **Q7, v1 zero-shot.** One pseudo-pixel of window-median ρ at the SRF centroids, unused slots masked (λ 500), zero geometry input, context off. It is descriptive only and not in the family.

## The writer's readings

| # | Reading | Assessment |
|---|---|---|
| 1 | Locked rows as members; cross-role guard not evaluated | Correct (P1). Disclose per F-4. |
| 2 | Index re-derived and must be equal | Correct; it is the strictest reading of Q4. |
| 3 | Q9 stations of any role; a row with no own station is not read, and is counted | Correct. |
| 4 | O42 "touched" categories; no merge = no coordinates | Correct (check 10). |
| 5 | Stamp set + O42–O44 + lock files; `require_go_row=False` only for the writer | Correct, but incomplete (F-1). |
| 6 | A dropped row on either estimand blocks the label | Stricter than Q6; for the lead (F-6). |
| 7 | Dry run all drawn, no cap | Confirmed (P2). The real path needs a test (F-2). |
| 8 | Bundle row independence | Correct: tested at materialisation (single rows, shuffled, reversed). |
| 9 | v1 "zero geo" = zero normalised input; λ 500 masked | A faithful reading of Q7. |
| 10 | Strata are point estimates only | Correct for descriptive strata (§6.3). |
| 11 | Freeze keys for the candidate builder | `FREEZE_KEYS` lists them. Add the F-1 row map. |
| 12 | True time blocks for Test-L rows | Correct; it does not affect scoring. |

## Mutations (8, mine)

| Result | Mutants |
|---|---|
| **Killed (3)** | L_div1, L_go_off, L_stamp_ro_off |
| **Survived (5)** | L_nat_any (F-3); L_cap_none_real, L_drawn_all_real, L_v3_off, L_selfmember (F-2) |

The code is correct on each surviving line. The gaps are in the tests.

---

## Addendum 1 (2026-12-14, 13:34 EST, from `date`): re-check of F-1 to F-6, and the test-isolation check (incident I-1)

**Under review.**

| File | sha256 |
|---|---|
| `sentinel/models/orbit_v3/looks_l.py` | `1ab40950e32c497891fdbc31ef044efe317ab58a1079191baaccb7c254aadfd3` |
| `sentinel/models/orbit_v3/testl_rows.py` | `c862168933365ae6b1e29ef82b1389e08173753cce6bc2110720807fd4542d85` |
| `sentinel/models/orbit_v3/claims_l.py` | `702b0337bcab31fccb8643399fde387d386d12f2f9fe86e6619df84db0e5d7b6` |
| `scripts/eval/orbitv3_test_l.py` | `7da6a65f7a71bb1920a7b71aa259b683897a38e176fe0e5ab57b999bfdb428d1` |
| `scripts/data/orbitv3_testL_history_index.py` (unchanged) | `b72cce73…` |
| `tests/test_orbitv3_test_l.py` | `628271355b2eb8cd…` |

- **Tests:** **60 passed**, under the audit hook (real roots read-only, 0 writes refused).
- **The diffs:** I read the diffs against the reviewed versions.
- **Mutations:** 13, run against a scratch tree whose own baseline passes. A first batch was scored against a scratch tree that lacked the registry copy, so every mutant looked killed. I discarded it and re-ran.
- **The lead's decisions applied:** the exact F-4 wording; F-6 confirmed; F-5 GPU through the lock helper, keeping `warn_only`, with every determinism warning recorded.

### Verdict on the re-check: PASS WITH FIXES

R-1 is required by the lead's F-5 ruling. R-2 is required before the candidate (Low).

**F-1, fixed in the code.**
- `STAMPED_REQUIRED` adds the draw, M2L comparator and look reviews.
- `REQUIRED_ROWS`:
  - the copy pin `434c7a51058c` (experiment, metric, path and sha);
  - the lead stamps `3933f7dfe43f` and `79fd5fea4b0b`, each mapping exactly its listed files, with every file re-hashed now;
  - `check_binding_stamp` for the freeze-named binding-MDE stamp (lead, the record at its sha).
- The FREEZE's `required_rows` must equal all four, so the go row covers them.
- `test_f1_real_required_rows_hold_now` confirms that the three fixed rows hold in the real registry today.

**F-2, fixed.** `f2_real_look_on_synthetic_test_rows_runs_once` kills all four former survivors: L_cap_none_real, L_drawn_all_real, L_v3_off and L_selfmember.

**F-3, fixed.** L_nat_any is killed.

**F-4, fixed.**
- `claims_l.HISTORY_DISCLOSURE` is the lead's exact text. It is in `DISCLOSURES` and in every label.
- The index record carries `n_targets_with_locked_members` and `n_links_to_locked_members`, keys only, before the claim (R_lockedcount_off killed).

**F-5, fixed except R-1.**
- `--gpu` is required; a CPU run and GPU 2 are both refused (R_cpu_ok and R_gpu2_ok killed).
- `CUBLAS_WORKSPACE_CONFIG`, cuDNN deterministic and `use_deterministic_algorithms(True, warn_only=True)` are set.
- The device is recorded in `predict.json` and the summary.

**F-6:** confirmed by the lead. The isolated test exists.

**R-1 (required by the lead's F-5 ruling). Determinism warnings are neither captured nor recorded.**
- Neither `orbitv3_test_l.py` nor `looks_l.py` wraps prediction in `warnings.catch_warnings` or anything similar. Under `warn_only=True`, a missing deterministic kernel only prints a `UserWarning` to stderr, and nothing reaches `predict.json` or the summary.
- **Fix:**
  - wrap `predict_rows` (Atlas, bundle, D3, v1 zero-shot) in `warnings.catch_warnings(record=True)` with `simplefilter("always")`;
  - record every warning (category, message, filename:lineno) in `predict.json` and the summary, with a separate count of the determinism ones (message naming "deterministic" or "use_deterministic_algorithms");
  - make the dry run refuse on a non-zero determinism count, so it shows zero, as the lead requires.

**`warn_only` versus strict mode (the lead keeps `warn_only`).** I agree.
- A strict-mode error inside the claim would spend the look. With R-1, any non-deterministic kernel becomes a recorded and disclosed event instead.
- **Probe:** strict mode on GPU 1 (RTX 2080 Ti, torch 2.7.1+cu118, through the lock helper), over the op types Atlas uses at inference:
  - `index_add` on CUDA, which Atlas uses to pool its view-S and view-A embeddings (`atlas.py` 184–189);
  - `TransformerEncoder` with a key-padding mask (fast path);
  - `MultiheadAttention`, `Embedding` and index gathers.
- **Result:** all ran with no determinism error, and repeated calls were bit-equal. The only warning was PyTorch's "nested tensors … prototype" `UserWarning` from the encoder fast path, which is not a determinism warning. R-1's filter must not count it, but it should be recorded.
- **What remains:** the probe covers the op types, not the full model. The GPU dry run is the evidence the lead asked for: zero determinism warnings on the real Atlas forward.

**R-2 (Low; required before the candidate). `load_freeze`'s F-1 wiring is not tested.**
- `check_required_rows` and `check_binding_stamp` are tested as functions. But deleting their calls in `load_freeze`, or the `required_rows` equality, is not caught: R_reqrows_off, R_bstamp_off and R_reqids_off survive.
- **Fix:** add `load_freeze` tests with a candidate/FREEZE in a tmp repo where one required row is missing, the binding stamp is wrong, and `required_rows` names a different set.

**Mutations, re-check (13).**

| Result | Mutants |
|---|---|
| Killed | L_nat_any, L_cap_none_real, L_drawn_all_real, L_v3_off, L_selfmember, R_stampfile_off, R_gpu2_ok, R_cpu_ok, R_disclosure_off, R_lockedcount_off |
| Survived | R_reqrows_off, R_bstamp_off, R_reqids_off (R-2) |

### The test-isolation check (the lead's request after incident I-1)

**Question:** can any test in these files reach a real `sentinel_runs`, `docs` or registry path under a guard mutant, because the test relies on a guard alone and not on redirected paths?

| File (sha) | Isolation | Tests that rely on a guard alone |
|---|---|---|
| `tests/test_orbitv3_test_l.py` (`62827135`) | **Isolated.** Autouse fixtures set `paths.RUNS_ROOT` to tmp (module and test level), guard `_excl_write`, stub `_log_result` in `looks_l` and the script, and compare the real `test_looks` tree before and after. `main` tests stub `TrainingRun`, which otherwise appends to the repo's `TRAINING_LOG.md`. The `docs` constants (`FREEZE_FILE`, `CANDIDATE_FILE`) are real, but no look code writes `docs`. | None found. |
| `tests/test_orbit_r3_m2l_comparators.py` (`aa3fb67c`) | **No path redirection in the file.** `OUT_REAL` and `paths.RUNS_ROOT` are real. | **`test_write_needs_passed_dry_run`.** The code pin is stubbed to pass, and `S.main(["--write", …])` is stopped only by the `--expect-dry-run`, parity and `--out` guards. With one of them mutated off, `main` loads the real table and writes parts under the real `sentinel_runs/orbit/v3/comparators_L/`. *Not guard-alone:* `test_dry_run_never_under_runs` (`check_out` only checks, never writes); `test_write_requires_code_pin_first` (a stub `load_k2_selection` raises first). |
| `tests/test_orbitv3_testL_draw.py` (`129ca06c`) | **No registry redirection.** | **`test_d9_a_second_pin_is_refused`.** `OUT_CSV`/`OUT_JSON` are tmp and `read_registry` is stubbed, but `log_result` is not, and `pin()` passes no registry path. With the second-pin guard mutated off, `pin()` writes a pin row into the **real** `results/registry.jsonl`. In my draw review that exact mutant (D9) survived, and wrote into my scratch tree's registry copy. **`test_pin_refuses_without_the_written_files`** relies on the existence guard and, behind it, the real registry's existing pin row. No single mutant writes, but nothing is redirected. |
| `tests/test_orbitv3_d3rf.py` (`33fdca42`) | **Explicit tmp destinations everywhere:** `root=`, `registry_path=`, `repo=`, and `out`/`log_path` for the copy build. | None that writes. `S.main([… "--dry-run"])` with an invalid pair relies on `check_pair`, but a dry run writes nothing. |
| `tests/test_orbit_r3_m2l_power.py` (`f07b2722`; script `e6ac4ca4`; **its fix has not landed**) | `OUT_FILE` and `registry_path` are patched to tmp in most tests. | **`test_dry_run_scratch_only_and_no_registry`** still passes the real `paths.RUNS_ROOT/orbit/v3/m2l_power` and relies on the scratch guard alone: the I-1 path, still open. **`test_mode_refusals`**, case `["--dry-run", "--register", "--out", "/tmp/x"]`, would write to the literal `/tmp/x` under a mutant. That is outside `sentinel_runs`, but not `tmp_path`. |

**Recommendation for all five files.**
- An autouse fixture that sets `paths.RUNS_ROOT`, the registry default and every module-level output constant to tmp: `OUT_REAL`, `OUT_FILE`, `OUT_CSV`/`OUT_JSON`, `NONTEST_COPY`/`LOG`, the history-index directory. These are computed at import, so patching `paths` alone does not move them.
- Stub `log_result` and `TrainingRun` at the module level.
- A module-scope before/after hash of the real trees, as `test_orbitv3_test_l.py` does.
- Then no guard is the last line of defence, under any mutant.

---

## Addendum 2 (2026-12-14, 14:09 EST, from `date`): R-1, R-2, the draw-test change, and the stamp-set check

**Under review.**

| File | sha256 |
|---|---|
| `scripts/eval/orbitv3_test_l.py` | `f8bb00b2eb06505c08945fc1fe12afbd6423968c25d3afc05bffaaef7f7fa573` |
| `tests/test_orbitv3_test_l.py` | `6e742589c7f59db9d170642090d09b631fdb4a435f17e97e3798004a4767e1e4` |
| `tests/test_orbitv3_testL_draw.py` | `48ef472505c18acd7bd1cead070bf2afa51eddd6a6a1fdf8717671208990a9b5` |

- **Unchanged:** `looks_l.py` `1ab40950`, `testl_rows.py` `c8621689`, `claims_l.py` `702b0337`, the history index `b72cce73` and the draw script `be131e96`.
- **Tests:** `test_orbitv3_test_l.py` passes in full (66 tests) under the audit hook, with the real roots read-only and 0 writes refused.

### Verdict: PASS. R-1 and R-2 are closed.

**1. R-1, determinism-warning capture: closed.**
- **The diff:** the only change in the script is the capture.
  - Atlas, the bundle, D3 and v1 zero-shot each run inside their own `capture_warnings(stage, sink)`: `warnings.catch_warnings(record=True)` with `simplefilter("always")`, recording stage, category, message and file:line.
  - `warning_record` puts `warnings`, `n_warnings` and `n_determinism_warnings` into `predict.json`, and the summary carries the warnings and the count.
  - `check_determinism` refuses in a dry run, before sealing, on a non-zero count. The real look returns the count and never aborts.
- **Probe on the real torch alert** (GPU 3 through the lock helper, RTX 2080 Ti, torch 2.7.1+cu118), using the look's own `capture_warnings`, `warning_record` and `check_determinism` under `use_deterministic_algorithms(True, warn_only=True)`:
  - `torch.histc` on CUDA, which has no deterministic kernel, emits the UserWarning "_histc_cuda does not have a deterministic implementation, but you set 'torch.use_deterministic_algorithms(True, warn_only=True)'…". The classifier counts it as a determinism warning.
  - The same op in a second stage is captured and counted again, so the alert is not emitted only once per process.
  - `scatter_add_` and `index_put_(accumulate=True)` raise no warning: both have deterministic CUDA kernels.
  - The dry run refuses on the count; the real look returns 2.
- **Exceptions are not suppressed.** An exception raised inside `capture_warnings` propagates. The context manager has `try/finally` and no `except`, so the look's abort path is untouched.
- **Mutations:**

  | Mutant | Change | Result |
  |---|---|---|
  | W_atlas_uncaptured | Atlas not wrapped | Killed (`r1_every_prediction_path_captures_warnings`) |
  | W_dry_no_refuse | The dry-run refusal removed | Killed |
  | W_check_not_called | `check_determinism` never called | Killed |
  | W_record_off | The record not written to `predict.json` | Killed |
  | W_classifier_any | The "prototype" exclusion dropped | Survived; **equivalent** for the known messages, because the nested-tensor prototype warning does not contain "determinis" |

**2. R-2, `load_freeze`'s F-1 wiring: closed.** R_reqrows_off and R_bstamp_off are killed by `r2_load_freeze_checks_the_required_rows`, and R_reqids_off by `r2_load_freeze_refuses_other_required_rows`.

**3. The draw-test change (recorded here, as the lead directs; the draw review stays closed at 0444).**
- `tests/test_orbitv3_testL_draw.py` changed from `129ca06c` to `48ef4725`.
- The diff is tests only: an autouse `_isolate` fixture redirects `DR.REPO`, `OUT_CSV` and `OUT_JSON` to tmp and makes `sentinel.core.registry.log_result` raise. `pin()` imports `log_result` at call time, so the stub takes effect.
- The draw script is unchanged at `be131e96`, and the draw pin `01a9ceafe8f3` does not list the test file.
- **I re-ran my second-pin-guard-off mutant (D9) against the new test file:**
  - `test_d9_a_second_pin_is_refused` now **fails loudly** with "a test tried to write a registry row";
  - the real `results/registry.jsonl` and my scratch tree's registry copy are both byte-identical before and after.
  - The isolation finding of Addendum 1 is closed for this file.

**4. The stamp-set check, read-only, now.**
- All 26 `STAMPED_REQUIRED` files are present.
- `check_stamped` refuses on exactly one file: `reviews/orbit_v3_m2l_look_review_20261214.md: not read-only`. That is the expected state until the lead locks this review. The other three reviews (D3, M2L comparators, draw) are already 0444.
- `check_required_rows` holds on the real registry for `434c7a51058c`, `3933f7dfe43f` and `79fd5fea4b0b`. The stamped files re-hash to their stamped shas: the D3 review `4189846a`, the M2L comparator review `19872b65`.
- `test_f1_real_required_rows_hold_now` passes.
- **Note for the FREEZE:** this addendum changes the sha of the look review. The FREEZE's `stamped_sha256`, and the go row, must name the file as the lead locks it.
