# Verification: NEON pin `29a1496307bc`, deviations 06 rulings D6-2 and D6-3 (stamp row `591811d53920`)

**Times, all from `date -u`:**
- the static work started at 22:01:25Z (the pin diff);
- the tests ran from 22:23:15Z to 22:39:17Z;
- the last check ran at 22:49:27Z.

This file's write time is its file-system time; no write time is claimed here.

**Reviewer:** the independent Claude agent that wrote the NEON delta review, the B-fix re-check and the Y-1 verify.

**Mode:** read-only.
- No file was edited except this one, and no registry row was written. Nothing was fitted on real data.
- I read M3's live pre-fit outputs (plan v2, the manifest and the archived states) and wrote nothing to them.
- Synthetic states were fitted in pytest sandboxes only.
- No NEON test-block row and no England label was read.
- Every run was one at a time, at 4 threads, `nice -n 15`, `python -B`, with no pytest cache.

## Verdict: **PASS**

| Check | Result |
|---|---|
| `seed_rule.py` holds `DESCRIPTIVE = ("log_tn",)` and the baseline plan; every scorer and pre-claim check uses them; `prefit_extra.py` is untouched | **yes** |
| The candidate is regenerated without TabPFN in `PARITY`, and only `log_doc` and `log_no3` change, to `xgb_v4clr_context` (rows `586c2a675664`, `03fbcb8e02a0`) | **yes** |
| The supersession: an in-memory check refuses unless the re-fitted `log_chla` equals the old state, bitwise or within B-4 | **yes** |
| The supersession: archiving happens only after the check passes, and each entry is recorded with its reason | **yes**, by reading and in the first three live records |
| The supersession: a unit counts as done only with all three targets | **yes** |
| N-1, the GEO writer test | **yes**, and it has teeth |
| N-6, the note on the bound near zero | **yes** |
| The new tests fail on `fdc37cc47896` | **yes** for the three deviations 06 tests. N-1 passes there by design, as it covers behaviour `fdc37cc47896` already had |
| Nothing else changed | **yes** |

## The pin

- **`29a1496307bc`** (`microbe_round3/code_pin`, 22:00:15Z): 37 files, equal to the working tree at 22:01:25Z and at 22:49:27Z. The data pins are unchanged.
- **The intermediate pin.** `3277105b9389` (21:45:35Z) went stale within minutes: `microbe_prefit_extra.py` changed at 21:46:32Z (file time). `29a1496307bc` covers that change.
- **Against `fdc37cc47896`** (unified diffs against my copies of its files, each hash-checked against that pin row):
  - **added:** the no-TabPFN ruling rev1, deviations 06 and its lead rulings, `tests/test_microbe_dev06_neon.py`;
  - **changed:**
    - `seed_rule.py`, `prefit_look.py`, `geo_look.py`;
    - `microbe_final.py`, `microbe_prefit_extra.py`, `microbe_freeze_candidate_v2.py`, `microbe_code_pin.py`;
    - `tests/test_microbe_prefit_look.py` and `tests/test_microbe_ssb_scoring.py`;
  - **removed:** nothing.
- **`prefit_extra.py` is untouched:** `1e1d3e16…` in the pin and in the tree. Every R2 module is unchanged.

## The descriptive list and the baseline plan live in `seed_rule.py`

**`seed_rule.py` adds:**
- `DESCRIPTIVE = ("log_tn",)`;
- `baseline_source`, `extra_units` and `predict_baselines`. They are the `prefit_extra` logic with the new list. They call `prefit_extra`'s unchanged `main_models`, `baselines` and `predict_pinned_extra`.

`write_p` uses the new `predict_baselines`.

**Users** (grep of `sentinel/` and `scripts/`):

| Who | What it now uses |
|---|---|
| Scorers | `microbe_final.score` and `geo_look.score` use `SR.DESCRIPTIVE` |
| Writers | `write_p` and `geo_look.predict` use `SR.predict_baselines` |
| Pre-claim checks | `prefit_look.required_extra_parts` and `required_extra_units` (R1 coverage, and through `all_parts` the R2 to R6 checks and the closure) use `SR.extra_units`; `rehearse_writers` uses `SR.baseline_source` |
| Candidate | records `SR.DESCRIPTIVE` |
| Extra pre-fit | plan v2 comes from `SR.extra_units` |

**The only remaining use of the old `prefit_extra` plan** is the fallback in `microbe_prefit_extra.fixed_plan` (`:143-145`). It runs only when neither plan file exists, and plan v1 exists (N-a).

## The regenerated candidate

- **`PARITY`** loses `tabpfn_clr` and `tabpfn_v4clr`. `GOVERNING` adds rev1, deviations 06 and its rulings, and the stamp rows are recorded.
- **The comparison.** I compared the regenerated candidate (file time 21:45:55Z) leaf by leaf with the previous one (file time 03:38:28Z).

  | P baseline | Model | R² | Row |
  |---|---|---|---|
  | `log_doc` before | `tabpfn_v4clr` | 0.4041 | `b2f88f8432b2` |
  | `log_doc` after | `xgb_v4clr_context` | 0.3976 | `586c2a675664` |
  | `log_no3` before | `tabpfn_clr` | 0.2637 | `9d96c8440155` |
  | `log_no3` after | `xgb_v4clr_context` | 0.2625 | `03fbcb8e02a0` |

  - These six leaves are the only differences in the `model` block.
  - The `model_geo` block has 0 differences.
  - The other top-level differences are bookkeeping: artifacts, the creation time, governing hashes, the pending list, scoring-code files and hash, and stamp rows.
- **TabPFN remnants.** "tabpfn" appears in the candidate only as the new ruling and stamp keys, and as one hashed scoring-code file (N-e).

## The supersession (`microbe_prefit_extra.py`)

**Plan v2.**
- `--new-plan` writes `prefit_plan_extra_v2.json` once (O_EXCL, 0444) through `SR.extra_units`, with `supersedes_plan_sha256` set. Later calls use it.
- **The live file** (22:44:16Z):
  - its descriptive list is `["log_tn"]`;
  - its `candidate_sha256` is the regenerated candidate's, and `supersedes_plan_sha256` is plan v1's;
  - it has the same unit keys as plan v1. Only the six P `xgb_v4clr_context` model-seed units change, to `[log_doc, log_no3, log_chla]`. Over 19 domains these are D6-2's 114 units.

**Refusal and the in-memory check.**
- A unit whose targets differ from plan v2 is refused unless `--supersede-reason` is given. A change of params is refused always.
- The new state is fitted in memory. The old state is loaded through its sha256.
- `compare_with_superseded` predicts the shared targets (`log_chla`) on the domain's own development rows. It requires the same NaN pattern and `oof_gap` within the stamped B-4 bound, and records whether the predictions are bitwise equal.
- On failure the script exits, and nothing is moved or written.

**The archive, only after the check passes.**
- `archive` moves the old state to `extra/superseded/<stamp>/…` (`os.replace`; it refuses a second archive). It moves the entry to the manifest's `superseded` block, with its reason and the check.
- The manifest is saved before the new state is written.
- The new entry records `supersedes` (archived path, sha256, check).

**Counting.** `n_this` counts a unit only if its targets and params equal plan v2's.

**The first three live records** (`P:timeout`; read at 22:49:14Z):

| Unit | Check | Archive | New unit |
|---|---|---|---|
| D01, seed 0 | `ok`, bitwise, `max_abs` 0.0, 49 rows | present, hashes to the old pin (`7d6c562847bd` unit) | 3 targets under `29a1496307bc`, written 22:46:22Z, file hash checks |
| D01, seed 1 | the same | the same | written 22:47:38Z |
| D01, seed 2 | the same | the same | written 22:49:06Z |

- All three records carry the same reason, which cites D6-1/D6-2 and row `591811d53920`.
- The manifest records plan v2's sha256 and pin `29a1496307bc`.
- At that time, 54 of the 57 `P:timeout` units were still to be superseded. There is no `PREFIT_CLOSED.json` yet.

## N-1 and N-6

- **N-1.** `test_n1_the_geo_branch_of_the_writers_is_checked` covers the GEO branch: a G family with a stochastic genus reference, beside P.
  - It requires the writers to pass and the G frames and ids file to be written.
  - It requires a 1e-3 G seed shift to be refused.
  - With the GEO comparison removed, it fails (`DID NOT RAISE`).
- **N-6.** `oof_gap`'s docstring now records:
  - the headroom near zero (about 2× for |ref| below about 0.1, against about 5× elsewhere);
  - that the decision rests on the share of the bound, never on the ulp count;
  - that the closure records the largest share for the reviewer to confirm.

## Tests

**Current tree** (one run each):
- `test_microbe_dev06_neon.py`, `test_microbe_prefit_look.py` and `test_microbe_prefit_extra.py`: **26 passed**, exit 0 (22:23:15–22:24:02Z).
- `test_microbe_ssb_scoring.py`: **5 passed**, exit 0 (22:25:23–22:39:17Z). This includes the descriptive-list mutation check, which now uses `log_tn`.

**Against `fdc37cc47896`'s code files** (scratch copy, new tests; 22:24:24–22:25:06Z):

| Test | Result | Evidence |
|---|---|---|
| `test_d6_the_looks_plan_lives_in_seed_rule_with_log_tn_alone_descriptive` | **fails** | no `seed_rule.DESCRIPTIVE` |
| `test_d6_a_refit_holding_more_targets_reproduces_the_archived_one` | **fails** | no `compare_with_superseded` |
| `test_d6_archive_keeps_the_old_state_and_records_the_supersession` | **fails** | no `archive` |
| `test_n1_…` | passes, by design | it covers the existing GEO branch; the mutation above shows its teeth |

**Test changes.**
- The B-2 test now uses `SR.baseline_source` and `SR.predict_baselines`.
- The ssb scoring test's descriptive case moves from `log_doc` to `log_tn`, keeping its mutation check.
- No assertion was weakened.

## Notes (non-blocking)

- **N-a (Info). The stale fallback.** `microbe_prefit_extra.fixed_plan`'s fallback (`:143-145`) still builds from `prefit_extra.extra_units` and its old descriptive list. It is unreachable while plan v1 exists; switch it to `seed_rule` at a later pin.
- **N-b (Info). The order is not under test.** The supersession loop's ordering (check, then archive, then save; a refusal moves nothing) is verified by reading and by the live records, not by a test. Its three pieces are each tested.
- **N-c (Info). The stamp.** `superseded_at` and the archive folder carry the process's start stamp (20261208T224439Z), not the moment of each move. The new unit's `written` time bounds that moment.
- **N-d (Info). The old list stays in `prefit_extra.py`.** `prefit_extra.py` still defines its own `DESCRIPTIVE = ("log_tn", "log_doc", "log_no3")` and plan functions, because it must stay untouched (B-3). No look path uses them; `seed_rule.py`'s docstring says so.
- **N-e (Info). A TabPFN file is still hashed.** The NEON scoring hash still includes `sentinel/models/chemtox/tabpfn_model.py`.
  - It is a lazy import inside the TabPFN branches of the frozen fit modules (`baselines.py:291`, `v4mr.py:385`).
  - It is hashed, never run, since no TabPFN model is named in the candidate.

Scratch: `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/n06/`.
