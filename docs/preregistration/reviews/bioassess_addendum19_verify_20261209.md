# Independent verification: M5 SENTINEL-Biota round 3, code-pin entry addendum_19 (scheduling only)

**Date:** 2026-12-08, 20:38–20:53 EST. Times are from `date` on the host; the file is dated 2026-12-09, as requested.

**Reviewer:** the independent reviewer of the addenda 10–15 review and of the addendum_17–18a re-checks.
- Read-only: I wrote only this file.
- Tests, mutations and timing probes ran in scratch copies (`tree19`, `tree19.mut`, `tree18a.a19`) under the CPU rule.
- Every launcher run used the a19 test harness's stand-in runner, with paths in temporary directories. No real MEMLM
  pass, lane, registry or ledger was touched.

**Entry.**
- sha256 `9c2a467185d7b512690ed1de3682fddf6e0f26c734441bc79a6c98170641ce30`, row `2651aa599ad5` (01:37:53Z), 254 files.
- `extra.files` equals the table. `codepin_sha256` equals the entry's hash, and `pre_review` is true.
- The entry only adds files:
  - `bioassess_r3_memlm_units_19.sh`, `bioassess_r3_cpu_rules_19.sh`, `bioassess_r3_postg4_cpu_19.sh`;
  - the registrar and `test_bioassess_r3_a19.py`;
  - the addendum_18a document.

## Verdict: **PASS**, on the switchover condition in §5

## 1. MEMLM is unchanged

- Every addendum_18a pin (248) is carried into addendum_19 with the same hash, and all of them match the disk at 20:40.
- No pinned file changed. This covers:
  - the MEMLM runner `bioassess_f_memlm_fdev.py` (`37d1f198…`);
  - the authors' runner, the French runner and the D-4/B7/B7a rulings;
  - the lanes scripts.
- MEMLM's model code, inputs, forms and variants are therefore byte-unchanged.

## 2. `bioassess_r3_memlm_units_19.sh`

| Requirement | Verdict | Evidence |
|---|---|---|
| One unit per atomic claim | **PASS** | `mkdir claim_<track_variant_form_target_unit>`. An item is one cell, and a pass runs that cell's MEMLM units with `--units g --targets t`. Mutation U1 (`mkdir -p`) is caught by the test. |
| A dead lane's claim is taken over only after its pass has ended (no double fit) | **PASS** | `held()` holds a claim while its lane **or** its pass is alive (a zombie counts as gone). Takeover is an atomic `mv` of the claim to `orphan_…` and then `mkdir`, so exactly one lane wins. **The a19 test does not check the timing**: mutation U2 (lane-only liveness) survives it. My timing probe does: on the a19 code, the taken-over item starts only after the dead lane's pass has ended; under U2 it starts while that pass is alive. |
| Exit 3 (deadline) and 124 (kill) resume | **PASS** | `run_item` reruns the same item in the same lane, and the runner skips finished units. Any other exit marks the item failed and stops the lane. Mutation U6 (124 not resumed) is caught. |
| Each variant unit waits for its own invertebrate unit (B7) | **PASS** | A B item with `v ≠ inv` waits for `done_` of `(track, inv, form, target, unit)`. U3 is caught; the test checks start ≥ end. |
| `choose-form` runs once, after every F-A unit in both forms; B items run only in the chosen form | **PASS** | `choose-form` runs only when every A item is done, and it is claimed once. B items are listed with the chosen form only. U7 is caught. |
| CPU only, `CUDA_VISIBLE_DEVICES` empty | **PASS** | Exported empty, whatever the caller set. U4 is caught: the stand-in records an empty value. |
| Cap of 6 lanes, one copy per lane | **PASS** | Lanes are `M[1-6]`, and a lane lock (`flock -n`) refuses a second copy. Mutation U5 (`M[1-7]`) makes the lane-cap test hang rather than fail, because the M7 lane is accepted and waits at load 70. That is detected, but with no fast failure. |
| Extra lanes start only below load 60 and stop above 80 at a pass boundary | **PASS** | `gate` in extra mode calls `wait_start` before the first pass. At any later pass boundary, if the load is above 80 it logs, waits for load below 60, then resumes. U8 (stop at 90) is caught by both load tests. |
| Hand-over: a lane's first item waits for MEMLM passes of other pins to end | **PASS** | `pgrep` for MEMLM `run` / `choose-form` without this entry's pin, before the first item. **The a19 tests do not cover it**: mutation U10 survives them. My timing probe does: on the a19 code, a lane's first item starts only after a stand-in pass under another pin ends; under U10 it starts at once. |

## 3. `bioassess_r3_cpu_rules_19.sh` and `bioassess_r3_postg4_cpu_19.sh`

**CPU rules: PASS.**
- M5's base budget is 3 workers below load 60, 2 from 60 to 80, and 0 above 80 (`slot_ok`).
- The count covers:
  - the UK and French loops;
  - the launchers' python steps;
  - orphaned refs passes (D1);
  - MEMLM passes of other pins;
  - live base-lane passes, by marker.
- Extra-lane passes are not counted; they are the lead's allocation. U9 (extra passes counted) is caught.
- The host has 48 cores and 503 GB of memory, and a MEMLM pass uses about 1.9 GB, so six lanes fit.

**Post-G4 CPU part: PASS.**
- `REFS_FA`, `RD_FZ`, the F-Z list and the `variants` function are textually identical to `postg4_18`'s (equal
  hashes).
- The order is the same: c1 then cb for F-A and F-T, then cz, then x2 with `KILL_MIN=175` and one unit per pass.
- Each worker waits for a running loop of the same worker.
- `CUDA_VISIBLE_DEVICES` is empty, and there is no GPU, plan, table or region-offset stage.

## 4. Tests

- The 7 tests of `test_bioassess_r3_a19.py`:
  - pass on the a19 copy;
  - all 7 **fail on the addendum_18a tree**, where the launchers do not exist.
- **Full pinned suite on the a19 copy:** 261 passed, 1 skipped and 1 failed (the stamp-row test).
  - The skip and the failure both need the real registry, which the scratch copy lacks; the failing test passes on
    the real registry.
  - Together that is M5's 263.
- **Mutations of the launchers:** 10 run.
  - U1, U3, U4, U6, U7, U8 and U9 are caught by the a19 tests.
  - U5 is caught, but only by a hang.
  - U2 and U10 survive the a19 tests and are caught by my two timing probes.
  - **Low:** add the two timing checks to the a19 tests, and a timeout to the lane-cap test.

## 5. The switchover plan

The plan is safe **only if** the two stops are done as follows. In the live process tree at 20:52, the two launchers'
children differ:

- **`bioassess_r3_memlm_lanes_18.sh`: stop the whole process group, `kill -- -1678568`.**
  - Its lanes M1 and M2 are subshells (pids 1712433 and 1712434) in that group.
  - If only the main bash (pid 1678568) is stopped, lane M1 lives on. It would claim its next item from
    `memlm_items_18`, while the a19 lanes claim from `memlm_units_19`, a separate claim folder. The same cell could
    then be fitted twice.
  - The live pass (`timeout` pid 1712471, python 1712472) has its own process group. A group kill leaves it running,
    so it ends under its own pin.
  - The a19 lanes' hand-over waits for that pass.
- **`bioassess_r3_postg4_18.sh`: stop the main bash only, `kill 1678567`, not its group.**
  - The c1_F-A loop (pid 1681655) is in the same process group, 1678567. A group kill would stop it, against the
    plan.
  - With the main bash alone stopped, the loop and its pass continue. `postg4_cpu_19`'s c1_F-A worker waits for that
    loop.
  - The three GPU lane wrappers run in their own sessions (`setsid`), so they are untouched either way.
- **After the stops, before starting the a19 launchers:**
  - no process with `memlm_lanes_18` or `postg4_18` in its command line remains;
  - the live MEMLM pass, the c1_F-A loop and the GPU lanes are still running.
