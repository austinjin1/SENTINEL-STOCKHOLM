# M2 SENTINEL-Orbit, round 3: lead determination on the m2l_power pin (2026-12-18)

**F-1 is closed and the pin is NOT re-run, because the registered pin already covers the fix.** The re-review
reported the files ready "for the lead to re-stamp the pin writer and run the `m2l_power` pin." The lead measured
first and found there is nothing to re-pin: **row `b5b32ef2f824` postdates the fix by seven minutes.**

## 1. What the lead measured

| | |
|---|---|
| power script `orbit_r3_m2l_power.py` | **`a4b91b3a`**, 0444 — matches the re-review |
| tests `test_orbit_r3_m2l_power.py` | **`c8b21b9c`**, 0444 — matches |
| pin writer `orbit_r3_code_pin.py` | **`8a1f405c`**, 0444 — matches |
| review file, Addendum 1 | `9170cf0183a4d60b9632…` — matches |
| all three files' mtime | **2026-12-15T02:16:19Z** |
| registered pin row `b5b32ef2f824`, set `m2l_power`, 72 files | **2026-12-15T02:23Z** |

1. **The dry run reproduces the registered pin exactly.** `--set m2l_power --dry-run` lists **72 files**; the
   registered row lists **72**. Comparing the two maps: **0 files in the pin and not in the dry run, 0 in the dry
   run and not in the pin, and 0 changed shas.**
2. **So the pin was written after the fix, not before it**, and the three repaired files are already pinned at
   their repaired hashes. The re-review's recommendation was correct when the fix landed and had been overtaken by
   seven minutes.
3. **RULED: the `m2l_power` pin is NOT re-run.** A superseding row would assert that something changed since
   `b5b32ef2f824` when nothing did — **the same defect class as a correction that fixes nothing**, and on an
   append-only chain it would leave a permanent implication that the pin had been stale. `b5b32ef2f824` stands as
   the live `m2l_power` pin.

## 2. F-1 is CLOSED, on the re-review's evidence and the lead's confirmation

4. **The code-pin check now lists all three scripts** — the power script, the comparator script and K2's selection
   script — and a new test requires the pin writer's `m2l_power` line to match the script's own list. **60 tests
   pass in a fresh scratch tree**, real data read-only, no writes refused.
5. **The 72-file list contains the five modules F-1 named** (`devm.py`, `arm.py`, `seed.py`, `ssl.py`,
   `lakeset.py`) and both path-loaded scripts, at their expected shas.
6. **The other four pin sets still reproduce**: round3 at 76 files, `d3` at 49, `m2l_comparators` at 59 and
   `m2l_o44` at 60, file for file and sha for sha.
7. **Three mutants that undo the fix were all caught** by the tests, in a scratch copy, with no writes refused.

## 3. The limitation the re-review declared, now closed by the lead

8. **The re-review stated plainly that its completeness check was static only** — *"I did not trace the full dry
   run, which takes about 16 minutes against an 8-minute limit per call."* **The lead ran it.** It completed in
   under 25 seconds, not 16 minutes, and produced the 72-file list quoted above.
9. **Declaring the limitation is what made it cheap to close.** A reviewer that had claimed the traced check and
   skipped it would have left a static judgement wearing a dynamic one's authority. **The honest declaration cost
   one command.**

## 4. A structural note, not a defect

10. **The pin writer is not among the 72 files it pins.** This is the same shape as Hydro's guard sitting inside
    its own freeze globs and Sonde's verifiers inside theirs — but here it is **correct by the pin's own
    definition**: the pin covers the static import closure of the development fits, and the fits do not import the
    pin writer. **The guard for the writer is the new test, not the pin**, which is the right instrument for it.
    Recorded so the absence is not later read as a gap.

## 5. What this does and does not unblock

11. **Nothing in this determination is a claim, a gate or a look.** The `m2l_power` power analysis may proceed on
    pin `b5b32ef2f824`; the chl-a SOTA label (row `60baad57f53c`) is untouched and is not restated here.
12. **Notes N-1 to N-5 of the original review stand and do not block.**

## Lesson

**The right lead action was to do nothing, and it took four measurements to establish that.** The reviewer's
recommendation was sound, the fix was real, the tests pass — and acting on all of that would have written a
superseding pin row for a change that had already been pinned. **A recommendation to act is a hypothesis about the
current state, and the state had moved by seven minutes.** Checking the timestamp cost less than the row would
have.
