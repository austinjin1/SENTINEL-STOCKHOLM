# Independent review: M5 SENTINEL-Biota round 3, STAGED code-pin entry addendum_22

**Date:** 2026-12-15, 03:20–03:45 EST (times from `date` on the host).

**Reviewer:** the independent reviewer of addenda 10–21a.

**Read-only.** Only this file was written. All tests and mutations ran in scratch copies (`tree22`, `tree22.mut`, `tree21a`, and a fake prediction tree) under the CPU rule, never on repository files. No registry row was written, nothing was fitted, and no French test-block label was read.

**Object:** the staging tree `sentinel_runs/bioassess/round3/a22_stage`, not yet registered. The four staged files match M5's list byte for byte:

| File | sha256 | |
|---|---|---|
| `scripts/eval/bioassess_f_fdev.py` | `0d51c13aae32…` | +94 lines, 28 changed |
| `scripts/eval/bioassess_r3_register_codepin_22.py` | `568661d4d0c9…` | new |
| `tests/test_bioassess_r3_a22.py` | `b769bd1f8253…` | new |
| `docs/preregistration/bioassess_round3_addendum_22.md` | `c40740f039a9…` | new, before the pin table |

**The rebase is confirmed.** The staged `fdev` carries addendum_21a's line at L1536, `sys.modules[spec.name] = FN`. Diffed against the installed repository file `c6e2502f…`, the staged file adds only addendum_22's seed work and reverts nothing. Addendum_21a is row `6e0509b168af` (274 files), stamped `580d15a14438`, pinning `fdev` at `c6e2502f…`, so the staged tree does build on the stamped entry.

## Verdict: **PASS WITH CONDITIONS**

The seed plumbing is correct and the lead's first concern is satisfied in the code. Three conditions below. Two are test-only and cheap, and I would fix them **before** registration since the tests are pinned by it. The third needs the lead's ruling **before any replicate fit runs**.

## 1. The lead's first concern: a replicate cannot touch a stamped seed-0 file

**Verified, against the real stored files.**

- The seed is a **directory level**, and `pred_file` is unchanged by this entry: it already read `pred/<track>/<model>/seed<seed>/<unit>.parquet` with `seed=0` by default. A seed-1 path therefore cannot resolve to a seed-0 file. The sidecar is `f.with_suffix(".json")` on the same seed-specific path.
- **The real layout today:** under `sentinel_runs/bioassess/f_track/fdev_r3/pred` there are 786 files in 61 `seed0` directories (F-A 27 models, F-T 17, F-Z 17) and **not one file outside `seed0`**. Across the whole `sentinel_runs/bioassess` tree there are 114 `seed0` directories and no `seed1`/`seed2` directory at all, including the checkpoint trees. M5's statement that no fit has run at seed 1 or 2 is correct.
- **Every write path threads the seed.** The prediction file, the sidecar, the multi-output RF path, the F-Z `all` path and the `ma` checkpoint tree all take it. The two remaining writers that hardcode seed 0, in `stage_region_offset`, are dead code: that stage raises `SystemExit` on its first line, dropped under cd0b3e328877 / da4d6bb7c3a4.
- **Read paths default to seed 0** (`stored`, `_unit_frames`), so `table`, `decide` and `look-comparators` keep reading development exactly as before.
- `artifacts_dir` is recorded as the seed-agnostic parent, but `TrainingRun` only stores that string in its log and writes nothing into the directory, so nothing is clobbered.

The fixture test is strong: it runs a real seed-0 fit of `f_rf_member`, then a seed-1 fit, and asserts the seed-0 parquet **and** sidecar are byte-identical afterwards, the replicate exists under `seed1/`, the sidecars record 0 and 1, and the two predictions differ.

## 2. `check_seed`'s allow-list

**Correct.** `REPLICATE_MA = {"F-A": ("ma_full",), "F-Z": ("ma_zs",)}` and `REPLICATE_REFS` = `MEMBERS_F` on F-A and F-T, `MEMBERS_B2` on F-Z.

- F-T carries no `ma` entry, which is right: one F-A fit of `ma_full` writes both tracks' predictions in the same loop, so there is no separate F-T candidate fit. F-T does appear under `REPLICATE_REFS`, because its members are fitted per track.
- `ma_full` on F-A and `ma_zs` on F-Z match the stamped `decide` record (`c_single` = `ma_full` on F-A and F-T; `ens_f_member` = `ma_full`) and §9.5 for F-Z.
- The members are `f_rf_member`, `f_lgbm_member`, `b2_rf_zs`, `b2_lgbm_zs`. No TabPFN entry survives, consistent with stamp ruling B1, so the allow-list holds no model that `stage_refs` would reject as deferred.
- Refused at seed > 0, and tested: the ablations (`ma_inv`, `ma_full_rc`), every comparator (`wapls2`), a member of the wrong track (`b2_rf_zs` on F-A), a mixed list, any seed outside {1, 2}, and a timing run.

## 3. The reading I was asked to challenge: the inner validation split

**I read it differently, and there is decisive evidence the entry does not cite.**

`MA.inner_split(S, pool, inner_val_frac, inner_block_km, seed=0)` in `_fit_unit` holds the inner validation partition fixed for every replicate. The sibling runner in the same workstream does the opposite: **`bioassess_f_ukdev.py` L260–261 passes `seed=a.seed` to the same function.** That code is installed and stamped. So M5-F has already answered "which stochastic parts does a replicate reseed" on the UK side, and the answer includes the inner partition. Staging the French side at `seed=0` would leave the two runners of one workstream disagreeing on the meaning of a replicate seed.

The §7 quotation does not settle it either way. "Both definitions are those of the M5-X scorer" attaches to the two **statistic** definitions immediately above it, the seed mean and the per-seed pairing; it does not say what a seed drives inside a fit. The M5-X analogy is also inexact: what M5-X holds fixed is its **outer** fold file (`folds_sha256`), which corresponds to M5-F's stamped split, not to an inner validation partition drawn inside training.

Direction of the error matters. Holding the partition fixed removes a real source of run-to-run variance, so the three seeds agree more than the procedure warrants. That narrows the per-seed deltas Δ_s and makes the seed mean look less noisy, which **favours the candidate** on exactly the robustness conditions the positive labels depend on. The conservative choice is to reseed.

**My recommendation:** pass `seed=seed` to `inner_split`, matching `ukdev`. Keep the outer design fixed, as it must be, since it is the stamped split. If the lead prefers fixed partitions instead, then `ukdev` has to change to match, and that is a change to stamped code, not a one-line change to unstamped staging. Nothing pins the current reading, confirmed by mutation S12, so on the French side it remains the one-line change M5 describes.

## 4. Tests and mutations (scratch only)

- **a22 tests on `tree22`:** 6 passed. On the stamped `tree21a`: 4 failed, 2 passed, as M5 reported.
- **Every `tests/test_bioassess*.py` file on `tree22`:** the only failure is the known scratch-registry artefact.
- **Mutations: 9 of 12 killed.** Killed: the allow-list check removed; a third replicate seed allowed; `refs` ignores `--seed`; the prediction path drops the seed level; the sidecar always records seed 0; the timing guard removed; `ma` ignores `--seed`; the manifest never reports a missing seed; `predict_unit` ignores the seed.

**Three survived, and two are coverage holes:**

| Mutation | Why it matters |
|---|---|
| **S6** the `ma` checkpoint tree reverts to a hardcoded `seed0` | **Not caught.** This is the one place a replicate of the confirmatory candidate could overwrite a stamped seed-0 artefact: the BioSet-MA checkpoint tree `ckpt/<track>/<recipe>/seed0`. The staged code is right; nothing tests it. |
| **S10** the `ma` fit drops the seed from `fit_kw` | **Not caught.** With S6 this means the whole `stage_ma` replicate path is untested: no test asserts that a replicate of `ma_full` or `ma_zs` is a different fit or lands in its own tree. The byte-identity test runs `refs`/`f_rf_member` only. |
| **S12** the inner split follows the seed | Expected: nothing pins the open reading of §3 above. |

Addendum_21a's lesson was that a path no test executes is a path that breaks. `stage_ma` is the candidate's own stage.

## 5. A test that will fail as soon as the entry's own work is done

`test_a22_every_real_stored_seed_0_file_is_outside_every_replicate_path` asserts the **pre-state**, not an invariant:

```python
assert len(seed0) == len(files)
for s in REPLICATE_SEEDS_REAL:
    assert not list(REAL.glob(f"*/*/seed{s}/*"))
```

The moment `refs --seed 1` writes its first real file, both assertions fail. I demonstrated this on a fake tree holding one seed-0 file, running the test's assertions verbatim: "before any replicate: PASSES; after seed 1 has run: FAILS -> ['seed0', 'seed1']". The entry's claim that these two tests "assert a property of the stamped layout that holds today and must keep holding" is not right for this one: it stops holding on the entry's first legitimate use, and the pinned suite goes red.

Its fingerprint also pins nothing. The digest is computed and then checked with `assert len(digest.hexdigest()) == 64`, which is true of every SHA-256 digest, including an empty one. Nothing compares it to a recorded value, so the test cannot detect a change to a stamped seed-0 file.

The invariant the lead actually wants is expressible: no file under `seed1`/`seed2` shares a path with any seed-0 file, and the seed-0 set still matches a recorded fingerprint.

Minor: the second real-file test dereferences `REAL` with no `skipif`, unlike the first, so on a host without the development predictions it errors instead of skipping.

## 6. Other checks

- **`replicates` has end-to-end coverage**, per the addendum_21 rule: the manifest test runs the stage and asserts on the written `replicates_F-A.json`, including the per-seed completeness map, the missing list, the members, the §7 ensemble rule, the §9.3 seed rule, `pre_review` and the C7 disclosure. Mutation S9 is killed.
- **The ensemble rule is consistent** with the member lists: `ens_f = mean(ma_full, f_rf_member, f_lgbm_member)`.
- **Budget:** 117.6 six-thread job-hours for the two CPU seeds, taking the ledger from 218.1 to about 336 of the stamped 1,100, with a re-measure-and-stop rule before the run. Sound, and the GPU total is 7.5 GPU-h.
- **The registrar** chains from `bioassess_r3_register_codepin_21a.py` in the established pattern.
- The recorded `ftestlook.py:95` comment discrepancy (a stale "36" against `HOLM_FAMILY = 72`) is correctly left as a documentation note; 72 is the stamped maximum and the realised m = 20 rides separately, which is consistent with review item C5.

## 7. Conditions

**Before registration** (both are test-file-only, and registration pins the tests):

1. **Test the `ma` replicate path.** At minimum: a seed-1 `ma` run writes its checkpoint under `ckpt/<track>/<recipe>/seed1` and leaves the seed-0 checkpoint tree untouched, and the fit receives the replicate seed. Mutations S6 and S10 must fail the suite.
2. **Fix the real-file test** so it states the invariant rather than the pre-state: assert that no replicate path collides with a seed-0 path and that the seed-0 set matches a **recorded** fingerprint, and drop the assertion that nothing exists under `seed1`/`seed2`. Give the second real-file test the same `skipif` as the first.

**Before any seed-1 or seed-2 fit:**

3. **The lead rules on the inner split** (§3 above). My recommendation is `seed=seed`, matching the stamped `ukdev` L260–261. Whatever the ruling, it belongs in the entry as a dated line, because the stamped record is silent and the two runners currently disagree.

Nothing in the seed plumbing itself needs to change.

---

# Re-check of the changed bytes (2026-12-15, 03:45–03:55 EST)

M5 reports the three conditions met. **All three are met.** One gap remains, found by my own mutations, and it is the failure mode M5 asked about.

**Changed bytes**, matching M5's list; the registrar is unchanged at `568661d4…`:

| File | sha256 |
|---|---|
| `scripts/eval/bioassess_f_fdev.py` | `03ffcad72f31…` |
| `tests/test_bioassess_r3_a22.py` | `2214fba10774…` |
| `docs/preregistration/bioassess_round3_addendum_22.md` | `448de08dddd4…` |

`bioassess_f_ukdev.py` is **byte-identical to the repository** (`cmp`, not only the hash), at the pinned `d3496fab…`.

## Condition 3, the inner split: **met**

The lead's ruling `docs/preregistration/bioassess_round3_lead_ruling_seed_inner_split_20261215.md` is lead-written, row `8d14a3f87acc`, and its file hash `111c9e7c…` matches the stamp. It adopts `seed=seed`, citing the installed stamped `ukdev`, and leaves the outer split untouched. The call site now reads `MA.inner_split(..., seed=seed)` with the reason and the ruling row recorded beside it. Reverting it (**S13**) is caught.

## Condition 2, the real-file invariant: **met, and independently verified**

I recomputed the fingerprint from the real tree myself: **identical to the recorded constant**, over 786 files and 119.0 MB. It is computed over the right thing:

- the **sorted relative path** of each file, so the order is stable and names cannot collide across tracks and models, which the first version's bare `f.name` allowed;
- the size, and **the bytes of every file**: zero of the 786 files reaches the 2 MB threshold (the largest is 1.45 MB, `F-A/ma_inv/seed0/G6.parquet`), so the digest covers every byte of the stamped set today. The clause stays inert as long as the seed-0 set is frozen, which it is.

Mutation **S17** (a wrong recorded constant) and **S18** (the digest stops reading the bytes) are both killed, so the comparison is live and the bytes are really in it. The test now tolerates `seed1`/`seed2` appearing, refuses any seed directory outside {0, 1, 2}, and asserts that no replicate file lands in a seed-0 tree. Both real-file tests carry the same `skipif`. The test no longer self-invalidates.

## Condition 1, the `stage_ma` path: **met for the checkpoint tree, with one gap**

On the new tree: **7 passed**; on the stamped addendum_21a tree, **5 failed, 2 passed**, as M5 reports (my first run of this said 4, from a stale copy of the test file in the scratch tree; with the new file it is 5).

| Mutation | Before | Now |
|---|---|---|
| **S6** the `ma` checkpoint tree reverts to a hardcoded `seed0` | survived | **killed** |
| **S15** the `ma` predict call drops the seed | — | **killed** |
| **S13** the inner split reverts to seed 0 | — | **killed** |
| **S10** the `ma` fit drops the seed from `fit_kw` | survived | **still survives** |
| **S16** the `ma` stage's registry row records seed 0 | — | **survives** |

**S10 is the answer to M5's own question.** The new test stubs `_fit_unit`, so it asserts that the seed *arrives at* `_fit_unit`, not what `_fit_unit` does with it. Inside that function, `fit_kw = {..., "seed": seed, ...}` can be reverted to `0` with the whole suite green. The consequence is the worst available: every replicate of `ma_full` and `ma_zs` would be a **bit-identical refit of seed 0**, while the checkpoint trees, the sidecars and the replicate manifest all report three seeds, and the per-seed deltas Δ_s would collapse to zero spread on the confirmatory candidate itself. That is the same class of error as holding the inner split fixed, which the ruling has just rejected, only total. The inner split inside the same function is covered only by a source grep, not by execution.

**S16** is cosmetic by comparison: a replicate's `ma` registry row would misreport its seed.

## Remaining condition

**Before any seed-1 or seed-2 fit of the candidate:** close S10. Either exercise `_fit_unit` itself rather than stubbing it, capturing the `seed` that reaches `MA.fit_ma`, or extend the source assertion already used for the inner split to the `fit_kw` seed and the resume row. S16 can ride with it.

With that, the entry is sound: the ruling is implemented, the checkpoint tree and the predict path are tested, and the stamped seed-0 set is now protected by a live, byte-level, independently reproduced fingerprint.

---

# Second re-check: S10 and S16 (2026-12-15, 03:58–04:05 EST)

**S10 and S16 are closed**, confirmed by my own mutations, not M5's. Two items of the same class remain inside `_fit_unit`, and one of them is a wrong value written to disk rather than a coverage gap.

**Changed bytes**, matching M5's list. `fdev` is unchanged at `03ffcad72f31…`, and `bioassess_f_ukdev.py` is still byte-identical to the repository by `cmp`:

| File | sha256 |
|---|---|
| `tests/test_bioassess_r3_a22.py` | `98625767c032…` |
| `docs/preregistration/bioassess_round3_addendum_22.md` | `fea2134a104f…` |

**Counts confirmed:** 9 passed on the new tree; on the stamped addendum_21a tree, **7 failed, 2 passed**, the two being the real-file invariants. M5's counts are right.

## The mutations, run again on the new tests

| Mutation | Verdict |
|---|---|
| **S10** the `ma` fit drops the seed from `fit_kw` | **killed** (was surviving) |
| **S16** the `ma` stage's registry row records seed 0 | **killed** (was surviving) |
| **S20** the **chunked** fit drops the seed, `MA.fit_ma_chunk(**{**fit_kw, "seed": 0})` | **killed** — M5's point that the production path is the chunked one is right, and it is covered |
| S6 the checkpoint tree hardcoded to `seed0` | killed |
| S13 the inner split reverts to seed 0 | killed |
| S15 the `ma` predict call drops the seed | killed |
| S17 a wrong recorded fingerprint | killed |
| S18 the digest stops reading the bytes | killed |
| **S21** the resume-point registry row reports seed 0 | **survives** |

The new `_fit_unit` test does what it claims: it runs the real body and captures the seed at `MA.fit_ma`, at `MA.fit_ma_chunk` and at `MA.inner_split`, at seeds 0, 1 and 2, with no source grep. That is the right shape.

## A live defect the new test runs past: the checkpoint sidecar

At the end of `_fit_unit`:

```python
ck.with_suffix(".json").write_text(json.dumps({
    "recipe": name, "track": a.track, "unit": g, "seed": 0, ...
```

The seed is hardcoded. A replicate therefore writes its checkpoint into `ckpt/<track>/<recipe>/seed1/` and, beside it, a provenance record saying `"seed": 0`. The new test executes this line and does not look at it.

Demonstrated in a scratch copy, by re-running the entry's own `_fit_unit` test with one added assertion on the sidecar it writes:

```
PROBE seed=0: checkpoint dir=seed0 sidecar seed=0
PROBE seed=1: checkpoint dir=seed1 sidecar seed=0
AssertionError: the checkpoint sidecar of a seed-1 fit records seed 0
```

This is the same class as S16, which the lead required closed before registration: S16 was the stage-level registry row, this is the per-checkpoint record. It is not a correctness fault in the fit, which is now proven to take the right seed, and the files are in the right trees. It is a provenance fault, and a reader auditing seed provenance from the checkpoint sidecars would conclude that all three trees are seed 0. It also contradicts the entry's own change #2, "the registry row records it", and the prediction sidecars, which do record the seed. Addendum_23's freeze candidate hashes every `.pt` in `ckpt` into `artifacts`, so this record sits beside pinned artefacts.

Fix: `"seed": seed`, and one assertion on that sidecar in the test that already runs the line.

## Remaining, both one-liners inside `_fit_unit`

1. **The checkpoint sidecar's hardcoded `"seed": 0`**, with an assertion (above).
2. **S21**, the resume-point registry row's seed, revertible with the suite green. The code is right today; only the cover is missing. It can ride with the same assertion.

Everything the lead required is otherwise closed.

---

# Third re-check, final bytes (2026-12-15, 04:05–04:15 EST): **PASS**

Both one-liners are closed. I ran my own mutations and my own sweep. **No condition remains.**

**Final bytes**, matching M5's list. `bioassess_f_ukdev.py` is still byte-identical to the repository by `cmp`, and the registrar is unchanged at `568661d4…`:

| File | sha256 |
|---|---|
| `scripts/eval/bioassess_f_fdev.py` | `0dc7fe382ab9…` |
| `tests/test_bioassess_r3_a22.py` | `29686f0447b0…` |
| `docs/preregistration/bioassess_round3_addendum_22.md` | `28e00f45e0a5…` |

The `fdev` diff since `03ffcad7…` is exactly the one line I asked for, `"seed": 0` to `"seed": seed`, with the reason recorded beside it. Nothing else moved.

**Counts:** 9 passed on the final tree; on the stamped addendum_21a tree, 7 failed and 2 passed, the two being the real-file invariants.

## Mutations: 11 of 11 killed

| Mutation | Verdict |
|---|---|
| **S19** the checkpoint sidecar reverts to `"seed": 0` | **killed** |
| **S22** the checkpoint sidecar reports a constant `1` | **killed** — so the test checks the seed, not merely that it is non-zero |
| **S21** the resume-point registry row reports seed 0 | **killed** (was surviving) |
| S20 the chunked fit drops the seed | killed |
| S10 the fit drops the seed from `fit_kw` | killed |
| S13 the inner split reverts to seed 0 | killed |
| S6 the checkpoint tree hardcoded to `seed0` | killed |
| S15 the `ma` predict call drops the seed | killed |
| S16 the `ma` stage registry row records seed 0 | killed |
| S17 a wrong recorded fingerprint | killed |
| S18 the digest stops reading the bytes | killed |

## The sweep M5 asked for: no further hardcoded zero on the replicate path

I went through every `"seed": 0` and `seed=0` literal in the staged runner and classified each:

| Where | Live for a replicate? |
|---|---|
| Docstrings, the protocol quotes, `check_seed`'s message, `seed_rule` | text, not values |
| `stage_table`'s run config `{"track": …, "seed": 0}` | **correct**: the table stage reads seed-0 development only |
| `stage_region_offset` (3 literals) and `stage_variant_plan` | **dead code**, both raise `SystemExit` on their first line |
| `_mo_rf_unit`'s `mo_rf_fit_predict(..., seed=0)`, `aux_oof_features(..., seed=0)` and the region-descriptor helpers | **not reachable** for any replicate-allowed model |
| `refs`: the prediction file, its sidecar, the run config, the ledger label | all carry the seed |
| `ma`: the checkpoint tree, the fit, the chunked fit, the inner split, the predict calls, the prediction sidecar, the run config, the resume row, the checkpoint sidecar | all carry the seed |

So the answer is no: nothing on the live replicate path still records a hardcoded zero.

**One forward-looking note, not a condition.** `predict_unit` dispatches to `_mo_rf_unit` and `_bioinfer_unit` **without passing the seed at all**, and the `+rd` / `+aux` helpers are hardcoded to `seed=0`. Today none of that is reachable: I imported `fdev` and confirmed that none of `ma_full`, `ma_zs`, `f_rf_member`, `f_lgbm_member`, `b2_rf_zs`, `b2_lgbm_zs` is in `MO_RF_SPECS`, is a variant of one, or is `bioinfer`. But if the allow-list ever gained such a model, the replicate would silently fit at seed 0, which is the S10 failure class exactly: three identical replicates reported as three seeds. A one-line refusal of `seed > 0` on those routes in `predict_unit` would make a future mistake loud instead of silent. Worth a backlog line beside the rule the entry now records.

## Verdict on addendum_22: **PASS**

The ruling is implemented and tested by execution; the checkpoint tree, the fit, the chunked fit, the inner split, the predictions and every record beside a replicate artefact carry the replicate's own seed, each covered by a mutation that fails without it; and the stamped seed-0 set is protected by a live, byte-level fingerprint I reproduced independently. The entry may be registered from these bytes.

---

# Fourth re-check: the seedless-route refusal (2026-12-15, 04:18–04:28 EST): **PASS**

The lead asked for my forward-looking note to be closed in the entry rather than the backlog. **Confirmed.**

**Final bytes**, matching M5's list; `bioassess_f_ukdev.py` is still byte-identical to the repository by `cmp`, and the registrar is unchanged at `568661d4…`:

| File | sha256 |
|---|---|
| `scripts/eval/bioassess_f_fdev.py` | `ece1f538b74a…` |
| `tests/test_bioassess_r3_a22.py` | `b11d42fefdd9…` |
| `docs/preregistration/bioassess_round3_addendum_22.md` | `e86f378a9b6e…` |

**The diff is exactly the one change.** A `seedless` list is built in `predict_unit` from the four routes, the refusal raises when the seed is non-zero, and the `flags` line is hoisted so the `+rd` / `+aux` check can use it. Nothing else moved. The refusal sits **before every dispatch**, so it cannot be bypassed by the `mo_rf` or `bioinfer` returns, and the message names the route and cites §9.3.

**Counts:** 10 passed on the final tree; on the stamped addendum_21a tree, **8 failed**, with the 2 real-file invariants passing. M5's counts are right.

## Mutations: 17 of 17 killed

The six on the new guard, all **killed**: the refusal removed; narrowed to drop `+aux`; narrowed to drop `bioinfer`; narrowed to drop the multi-output RF; **made to fire at seed 0 as well** (so the test pins that seed 0 still runs these routes untouched); and **made unreachable for the `mo_rf` and `bioinfer` routes**, the ordering trap that would leave the guard in place but useless for the two routes it most needs to cover.

The eleven from the previous rounds were re-run on these bytes and remain killed: S19, S22, S21, S20, S10, S13, S6, S15, S16, S17, S18. Nothing regressed.

## The reachability claim, checked independently

I did not take the test's word for it. I loaded the staged runner and called `predict_unit` directly for **every model on `check_seed`'s allow-list** — `ma_full`, `ma_zs`, `f_rf_member`, `f_lgbm_member`, `b2_rf_zs`, `b2_lgbm_zs` — at seeds 1 and 2. **All twelve calls pass the guard**; none is refused. So the guard cannot block a legitimate replicate today, and the reading M5 and I share is confirmed by execution rather than by inspection of the lists.

I also checked the layer below, which a22 does not change: `fdev.fit_predict` threads its `seed` into every return path, including the route the four allow-listed members take, so there is no hidden seed-0 beneath `predict_unit` for them.

## Verdict on addendum_22, final: **PASS**

No conditions. Every value a replicate changes now reaches the fit and every record that carries it, each pinned by a mutation; the routes that cannot carry a seed refuse one loudly instead of repeating seed 0 in silence; and the stamped seed-0 set is protected by a fingerprint I reproduced byte for byte.
