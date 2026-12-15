# Erratum to the cross-workstream ruling on test GPU isolation (stamp row `8a751f5bf196`), 2026-12-15

**Item 2 of the ruling overstates the hazard, and the fault is the lead's.** It reads: "**Four test files call
`acquire_gpu`** ... This is not one careless fixture", and item 4 directed M1 to fix `test_sonde_v2.py`.

**Three of the four do not acquire a real GPU.** M1 corrected it and the lead verified every point from the files:

| File | What it actually does | Verified at |
|---|---|---|
| `tests/test_orbit_v2_resume_cuda.py` | **Acquires unconditionally** in a module-scoped fixture | line 30 |
| `tests/test_sonde_v2.py` | **Monkeypatches** `acquire_gpu` with `fake_acquire`, and the CPU rehearsal fixture replaces `GE.acquire_card` with a lambda returning −1. It asserts about the arguments passed, never about a card | lines 764, 2033 |
| `tests/test_core_gpu.py` | Saves `SENTINEL_GPUS` and `CUDA_VISIBLE_DEVICES`, sets them, and **restores both in a `finally`** with a module reload | lines 29–42 |
| `tests/test_hydromet_r3_fast.py` | **Skips** unless `SENTINEL_GPU_TESTS=1`; unset in M1's run | lines 69–70 |

So **the orbit fixture is the only unconditional real acquisition**, which is exactly consistent with the 23 failures
all being tests that sort after `test_orbit_*`. The ruling's own evidence pointed at one test and its item 2 claimed
four.

## Corrections

1. **Item 2's "four test files" is withdrawn.** One test acquires unconditionally; one is gated behind an opt-in
   variable; one restores the environment properly; one never touches a card.
2. **Item 4's direction to M1 to fix `test_sonde_v2.py` is withdrawn.** There is nothing to fix, and the file is
   **0444 and pinned** in stamped round-3 code pins 02, 03 and 14, so M1 could not have edited it in any case. The
   lead directed a workstream to change a pinned file for a defect it does not have.
3. **The rest of the ruling stands.** The mechanism, M1's `SENTINEL_GPUS=99` control, the finding that
   `sentinel/core/gpu.py` has no release function and no environment restore, the rule that no test acquires a real
   GPU, the prohibition on changing `acquire_gpu` under a live round, and the correction about
   `orbit/v3/m2l_power` are all unaffected. **`test_core_gpu.py` is the model**: it mutates the same globals and
   restores them in a `finally`.

## Lesson

The lead ran `grep -rln acquire_gpu tests/` and reported the **hit count as a hazard count**. A file that names a
function is not a file that calls it dangerously: two of the four name it in order to replace it, which is the
behaviour the ruling asks for. **Report what a call does, not that a name appears** — and this is the same fault the
lead has corrected in others four times today, most closely the `plan_ref` denominator and the `sites/` directory
mode: a measurement whose population is not the population the claim is about.

M1 was also right that the one real finding survives untouched. It corrected a ruling addressed to it, with file and
line evidence, rather than editing a pinned file it had been told to fix.
