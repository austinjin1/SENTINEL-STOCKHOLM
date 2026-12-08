# Re-check: M3 England H3 fixes against `microbe_ea_driver_review_20261208.md` (static)

**Date:** 2026-12-08, about 01:15–02:00 EST.
**Reviewer:** the independent Claude agent that wrote the England driver review.
**Mode:** read-only.
- No file was edited except this one.
- No registry row was written.
- Nothing was fitted on real data.
- No England label value was read, and no NEON test-block row was read.

**How "fails on the old code" was checked.** No old file was recoverable, so for each fix I reverted **only that fix's hunk** to the logic I read in the original review. That was done in a fresh scratch copy (data and runs roots set to scratch). I then ran the fix's tagged regression test against the copy: one run at a time, 4 threads, nice 15.

## Snapshot

**England code-pin row `7fd106a8af3b`** (`microbe_round3/code_pin_ea`, 06:17:51Z, `pre_review` true):
- 43 files, all equal to the working tree;
- data pins: `microbe_wq` `c43a6855…`, `microbe_wq_geo_dev` `b0c8e11f…`, `silva_138_2` `c779f51f…`;
- `ea_biofilm` is still None, because the stream has not run.

**Changed since the review:**
- `microbe_ea_final.py`, `microbe_ea_prefit.py`, `microbe_ea_code_pin.py`;
- `microbe_ea/look.py`, `models.py`, `plan.py`, `scoring.py`;
- `scripts/data/download_ea_biofilm.py` (`21f4218a…` → `72611621…`).

**New:**
- `microbe_ea/tabpfn_pin.py`, `microbe_ea/counts.py`;
- `scripts/eval/microbe_ea_predict.py`;
- `scripts/data/microbe_ea_{label_download,counts_only,150_loss}.py`;
- the lead rulings `microbe_ea_lead_rulings_20261208.md` (`8b59e917…`, 0444).

**Unchanged:** `design.py` (`798ccbfd…`, so E9 is open), `labels.py`, `power.py`, `rdp.py`, `store.py`, `warren.py`, `microbe_ea_ids.py`, `microbe_ea_rdp.py`, `testlook_ea.py` (`717ee477…`).

**Pipeline state.** Nothing in the England pipeline has run: no `ea_prefit/`, no ids file, no NEON or EA FREEZE. The fixed England plan will therefore be written with the E2 lists.

---

## Verdict: **PASS WITH FIXES**

- Every finding E1–E8 and E10–E13 is addressed. **E9 is open pending R3-A**: ruling EA-2 is deferred because `design.py` sits under the R3-A pin, and it must land before the EA freeze.
- Every fix that changed code has a regression test, and each of those tests **fails when its fix is reverted** (table below).
- No England label is read before the claim, apart from the sanctioned I-08 count-only script, which emits counts only.

### Fix before the counts-only run (it runs once)

- **X-1 (Medium). Count "labelled" the way the scorer does.**
  - Where: `microbe_ea_counts_only.py:76`.
  - Today it counts a cell as labelled if it is `notna` and not blank, on text read with `keep_default_na=False`. A literal `NA`, or a censored `"<0.01"`, therefore counts as labelled.
  - The scorer parses with `pd.to_numeric(errors="coerce")` (`labels.transform`), so such a cell is missing there.
  - The §4.5 decisions (≥ 500 labelled; ≥ 10 groups with ≥ 10) could then wrongly keep a head confirmatory.
  - Fix: count cells that parse to a finite number. That is still count-only. Record the non-numeric non-empty count beside it.

### Recommended before the EA freeze

- **X-2 (Low). Tie the predictions to the pinned inputs and data.**
  - `look.verify_predictions` (`look.py:222-241`) ties the predictions to the frozen state manifests.
  - It does not compare the manifest's `inputs` (NEON window taxonomy, `genus_rdp_ea`, `neon_windows230`) with the freeze's `ea_prefit.inputs`, and it does not record the `ea_biofilm` data pin.
  - Compare both.
- **X-3 (Low). Add `sentinel/data/microbe_geo.py` to the England `FIT_MODULES`** (`microbe_ea_final.py:180`). It supplies the family-G training targets (`attach_master` → `load_dev_targets`) and the GEO transforms of `labels.spec`.
- **X-4 (Low). Summarise the OOV share in the look's report.** Ruling EA-1 says the look's report gives each sample's OOV share. `oov_share.parquet` is computed before the claim and sealed, but the scorer never summarises it. Add its distribution (quartiles) to `RESULTS.json` and the summary row.
- **X-5 (Info). The TabPFN checkpoint pin.** `tabpfn_pin.py` says the checkpoint sha256 is pinned "here and in the EA code pin". In fact it is pinned through the `CKPT_SHA256` constant of `tabpfn_pin.py`, which is itself in the code pin and in `FIT_MODULES`. That is sound in effect; fix the wording, or add the checkpoint to `microbe_ea_code_pin.FILES`.
- **X-6 (Info).** The stream's per-run stats persistence (E10, `download_ea_biofilm.py`) has no test. The loss formula has one.

---

## Item by item

| # | Status | The fix (file:line) | Regression test | Fails when the fix is reverted |
|---|---|---|---|---|
| E1 | **fixed** | `scoring.seed_pairs` / `holm_seed_pairs` (`scoring.py:91-114`), used in `_versus` (`:143-149`), `score_heads` (`:186-194`) and `score_registered` (`:217-224`). | `test_e1_a_seed_whose_ci_includes_zero_blocks_the_claim_even_above_by_point` | **yes** (old point-estimate rule: `KeyError` at the test's line 111; the claim would be True) |
| E2 | **fixed** (tightening) | GEO heads take all four genus-CLR learners (`plan.py:79`); P keeps its frozen RF/XGB roles. | `test_e2_every_geo_head_gets_both_genus_clr_learners` | **yes** (single role: `AssertionError`) |
| E3 | **fixed** | `tabpfn_pin.py` (verify and load); `models.predict_tabpfn` (`models.py:308-318`). | `test_e3_tabpfn_is_pinned_and_the_vendored_shim_is_used` | **yes** (old chemtox loader: `AttributeError`, no pin error) |
| E4 | **fixed** | `microbe_ea_predict.py`; `look.write_predictions` / `verify_predictions` (`look.py:173-241`); the driver's `check_predictions`, then copy, re-hash, seal (`microbe_ea_final.py:253-290`). | `test_e4_predictions_are_made_before_the_claim_and_verified` | **yes** (without the pre-claim hash check the change is caught only *inside* the claim, `ProtectedDataError` at `:288`) |
| E5 | **fixed** | `check_lists_against_ids` (`:160-177`); seed sets in `check_states` (`:219-239`) and `check_predictions`. | `test_e5_a_freeze_list_short_of_the_ids_record_is_refused`; `test_e5_e6_…` | **yes** for both: the list check gives `DID NOT RAISE`; the seed check is caught through the expected error |
| E6 | **fixed** | `check_code_ties` over `FIT_MODULES` (`:180-216`); the closed record and 0444 manifests (`look.closed_record`, `:147-167`); flock, `refuse_if_closed` and `stage_close` (`microbe_ea_prefit.py:176-233`). | `test_e5_e6_a_missing_seed_or_a_foreign_code_pin_is_refused` | **yes** (see the note below the table) |
| E7 | **fixed** | `microbe_ea_label_download.py` (bytes only, `label_pinned`); `microbe_ea_counts_only.py` (I-08, `counts_only`, 0444 counts file); `counts.check_against` recomputes §4.5 before the claim. | `test_e7_a_freeze_whose_decisions_differ_from_the_counts_is_refused` | **yes** (`DID NOT RAISE`). See X-1 |
| E8 | **resolved by EA-1** | Docstring corrected (`models.py:12-15`); the OOV share is computed before the claim (`microbe_ea_predict.py:106-111`). The behaviour was already the pooled one. | none possible: the code behaviour did not change | n/a. See X-4 |
| E9 | **open** | EA-2 is deferred: `design.py:46` still drops unassigned reads before the vote. | — | — |
| E10 | **fixed per EA-3** | The stream keeps per-run stats (`download_ea_biofilm.py`); `microbe_ea_150_loss.py` reports quartiles, the median and the 5 % flag in a label-free row. | `test_loss_is_the_share_of_passing_reads_in_dropped_singleton_windows` | trivially (the script is new). See X-6 |
| E11 | **fixed** | `except BaseException` after the seal, giving `look_not_scored` and `SCORED.json` (`:499`); SIGTERM/SIGHUP → `SystemExit` before the claim (`:490`). | `test_e11_an_interrupt_after_the_seal_is_recorded_and_closes_the_look` | **yes** (old `except Exception`: `AssertionError`) |
| E12 | **fixed** | The test exists. | `test_e12_the_driver_refuses_without_python_I` | n/a by construction: the old code already refused; the finding was the missing test |
| E13 | **fixed** | Recorded in log E57; the later stream change is logged with `72611621…`. | — | n/a (documentation) |

**Note on E5-seed and E6.** When either check is removed, the test still fails, but through the E4 state-manifest tie (`PinError`), not the E5 or E6 error it expects. The look stays refused either way. E6 is still needed on its own: it catches states fitted under a stale code pin whose manifests never changed, which the E4 tie cannot see.

**Sanity.** The E1 test passes on an unmodified scratch copy (4.8 s).

## E1: the per-seed test, as stamped

**The rule.** For every pair (candidate seed s, comparator seed s′), `seed_pairs` runs the letter-group cluster Δρ bootstrap (B = 2,000). `holm_seed_pairs` applies Holm across the confirmatory heads **per (comparator, s, s′)**. For TON it applies Holm across all (model × comparator) keys, as the registered analysis does. `seeds_ok` needs every pair to reject with Δρ > 0 **and** `ci_low` > 0.

This is the route file's "Δρ > 0 with the 22-group cluster CI excluding 0 against each of them, in each seed, after Holm". The B4 deterministic clause follows from the pairing.

**Cost.** About 1,000 extra paired bootstraps on about 1,620 rows: roughly 20–25 min of scoring after the seal, inside the job limit.

## E3/E4: TabPFN pinned, shim vendored, everything predicted before the claim

**E3.**
- `tabpfn_pin.verify()` checks the version (2.2.1), and the checkpoint size (44,390,977 bytes) and sha256.
- **I re-hashed the cached checkpoint: `2ab5a07d…`, equal to the pin.**
- The shim is vendored, so no chemtox import remains, and telemetry is off.
- `predict_tabpfn` loads only through `tabpfn_pin.load()` and passes `model_path` explicitly.

**E4.**
- `microbe_ea_predict.py` runs after the ids freeze and the closed pre-fit. It verifies the closed record and every state, pins TabPFN, and takes the GPU lock when needed.
- It predicts every model of the ids file's lists on the frozen runs and writes each file once (0444), with a manifest tied to the state-manifest hashes.
- Before the claim, the driver verifies that manifest, the file set, every hash, the runs and the seed sets.
- Inside the claim it only copies, re-hashes and seals. The test makes `predict_any` raise to prove nothing is predicted inside the claim.

## E6: the code link, the lock and the closed state

**The code link.** `check_code_ties` requires the freeze to name a registered `code_pin_ea` row. That row and every unit's row must hash `FIT_MODULES` to the current files:
- the England fit modules, plus `tabpfn_pin`;
- the NEON fit modules, including `wa.py`.

**The lock and the closed state.**
- `stage_lock` is a flock per (stage, family).
- `refuse_if_closed` refuses after the EA freeze, after the closed record, or on a read-only manifest.
- `stage_close` requires every planned core and Warren unit, sets the states and manifests to 0444, and writes `EA_PREFIT_CLOSED.json` O_EXCL. `look.closed_record` checks it before the claim.

## E7: the label download, the counts-only step, the recomputed decisions

**The label download** runs under `-I`. It requires the 0444 ids file and an `ids_frozen` row, and runs once. It uses a new directory outside every root. It checks the size and md5 against the 11-10 pins, computes the sha256, sets 0444 and logs `label_pinned` (`microbe_ea_test`, `ea_england/label_download`). It never parses the file.

**The counts-only step** (I-08) runs under `-I`, once (O_EXCL), with the lead's approval reference, exactly one `label_pinned` row and a matching sha.
- It reads the file only to count: links by id, then counts non-empty cells per head and letter group.
- It writes the 0444 counts file (plus unit metadata, E16) and logs `counts_only` (`ea_england/counts_only`).
- The driver recomputes `added_family` and `demoted_by_counts` from that pinned file before the claim and refuses on any difference.
- Remaining gap: X-1.

## No England label before the claim

The only reads of the label file are:
- the driver's `EA.label_file` → `LB.read_labels`, after the seal (`microbe_ea_final.py:437-438`);
- the sanctioned I-08 count-only script (counts only).

The label download hashes bytes only. The prediction, pre-fit, look, counts-check, TabPFN and 150-loss code paths read no label file (grep).

## Tests

**Full England suite at the snapshot.** I ran `tests/test_microbe_ea_{design,models,plan,warren,rdp,scoring,labels,power,final,testlook,150_loss}.py` and `tests/test_ea_biofilm.py`, one run at 4 threads and nice 15: **101 passed** in 472 s.

**Reversions.** Ten runs: the sanity run passed, and all nine reversions failed as listed above.
