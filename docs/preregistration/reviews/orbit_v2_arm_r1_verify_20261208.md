# SENTINEL-Orbit: verification of R-1 (the code-pin check in `orbitv2_arm.py`)

**Reviewer:** independent reviewer (AI-assisted).
**Opened:** 2026-12-08, 18:02 EST. **Completed:** 2026-12-08, 18:12 EST. Both times are from `date`.

**Verifies:** finding R-1 of `orbit_v2_arm_baseblock_verify_20261208.md`, as accepted by the coordinator. The empty-`set` low item is deferred to the next version.

**Under verification.** The verdict applies to exactly these bytes:

| File | sha256 | Was |
|---|---|---|
| `scripts/train/orbitv2_arm.py` | `9fed032c66fe19f666cba186b1b14dfdcd0fa1bcf9502d7a808a0e6fd23c724f` | `84da7078…`, which equals HEAD and the backup `orbitv2_arm.py.pre_codepin` |
| `tests/test_orbit_v2_arm_codepin.py` (new, 3 tests) | `4455905c14b6670fd6425f78db02c3dee661c4ea94304edf7a16ec6daf113d74` | — |
| `tests/test_orbit_v2_arm.py` | `d1027f187b7470fc8c38a79aa7e6c89583594e6106cd70c345900c5a84dd69ee` | `0bd670e9…`, which equals HEAD and the backup `test_orbit_v2_arm.py.pre_basefill` |

**The code pin:** row `d48a0d370d66` (23:07:06Z), 76 files. It supersedes `e96cd6320937`, and no row supersedes it.

**State.** Nothing is launched: `sentinel_runs/orbit/v2/` holds only `comparators/` and `pretrain/`.

**What I did not do.** I read no data file and wrote no registry row.

## Verdict: PASS. A0 may launch.

| Check | Result |
|---|---|
| The diff is limited to the call and its test | **PASS.** The three `test_orbit_v2_arm.py` edits forced by the base fill are minimal and keep each test's intent. |
| A real run refuses on a changed pinned file | **PASS.** Shown on the real script, before any data read. |
| The new pin row's map equals disk | **PASS** |

## 1. The diff

**`orbitv2_arm.py`.** One hunk, in the real-run branch, right after `ST.require_stamp(...)`, adding:

```python
from sentinel.models.orbit_v3 import codepin as CP
CP.require_code_pin(CP.ARM_ENTRY, what=f"orbitv2_arm {arm} u{a.unit}i{a.init}")
```

- It sits before `run_dir`, the GPU lock (`PL.setup_gpu`) and every data load.
- So each queue segment checks the pin before it does anything else.
- Smoke runs are unaffected.
- Nothing else in the file changed.

**`tests/test_orbit_v2_arm_codepin.py`.** Three tests. The real `require_code_pin` runs against a stubbed registry and a stubbed current map, with the GPU step stubbed:
- a pinned `train.py` changed after the pin raises `CodePinError` naming it, and the GPU and data step is never reached;
- an unchanged closure passes and reaches that step;
- the checked entry is `CP.ARM_ENTRY`.

**`tests/test_orbit_v2_arm.py`, three edits.** These are needed because the base fill made three tests fail: they asserted the shipped arm files had an empty base.

| Test | Before | After | Intent kept |
|---|---|---|---|
| `test_real_run_needs_the_selected_v1_configuration` | each shipped arm file raised "not set", in real and smoke mode | each shipped file resolves to selection `cd8afa764afb`, scheme `base`. A copy of **each** arm file with `config_file: None` still raises "not set" in real **and** smoke mode | **Yes.** The refusal runs for all four arms on a single missing field, a sharper case than the old all-null base. My own check of the base-block verification refused each of the five fields separately. |
| the `main`-level refusal test | `main(--config a0.yaml)` raised "not set", with `setup_gpu` set to fail | the same call on an emptied copy of a0 | **Yes.** It still asserts the refusal comes before any GPU request. |
| the candidate test | built from a0's base, whose `candidate_sha256` was null | sets `candidate_sha256=None` explicitly | **Yes.** It is still "everything but the candidate sha", and still expects a `candidate_sha256` refusal. |

No assertion was removed, and no refusal now passes.

**Tests.** In a scratch copy of the repo, with an empty data root, 4 threads and nice 15: 3/3 code-pin tests and 19/19 `test_orbit_v2_arm.py` tests pass.

**Mutations of the new check. Both are killed.**

| Mutation | Killed by |
|---|---|
| the `require_code_pin` call removed | 2 of the 3 new tests, the changed-file refusal and the entry check |
| the call made on `ATLAS_ENTRY` | `test_the_check_is_on_the_arm_entry` |

## 2. A real run refuses on a changed pinned file

**Setup.** The **real** `orbitv2_arm.py` `main` ran in a sandbox:
- a fake repository root: symlinks to the real code and documents, plus a scratch registry holding the real stamp rows and selection row `cd8afa764afb`;
- a scratch data root with only the six SRF and RSR files the map hashes;
- a scratch runs root;
- `setup_gpu` stubbed to stop the run;
- an audit hook recording every file opened.

| Pin in the registry | Result | Data files opened |
|---|---|---|
| `train.py` sha changed | refused: `CodePinError` | none |
| `configs/orbit_v2/a0.yaml` sha changed | refused | none |
| `orbit_v2/arm.py` missing from the map | refused | none |
| a correct map, but `pre_review: false` | refused | none |
| no pin row | refused | none |
| the correct map (59 entries for the arm entry) | passed every gate (stamp, selection, code pin) and stopped at the GPU step | none |

## 3. The new pin row

**Row `d48a0d370d66`.**
- `pre_review` is true.
- It was written by the unchanged pin script `62ea4a56…`.
- I recomputed the map now (`pin_map(ALL_ENTRIES)` plus the two queues): it is **identical** to the row's 76 entries.
- Against `e96cd6320937`, the only change is `scripts/train/orbitv2_arm.py` → `9fed032c…`. Nothing was added or removed.

**The arm entry's closure.**
- It now has 53 code files, because `codepin` and its dependency are imported. All 53 are in the map.
- `require_code_pin(ARM_ENTRY)` returns `d48a0d370d66`.
- Tests are not in the map; no fit imports them.

## Evidence

All of it is in the reviewer's scratchpad: `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/atlas/`.

| What | Files |
|---|---|
| Snapshots | `r1_base/` (before), `r1_new/` (after) |
| Tests | `r1_tests.log` |
| Real-run check | `r1_realrun.py` |
