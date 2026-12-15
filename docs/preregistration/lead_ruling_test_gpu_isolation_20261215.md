# Cross-workstream lead ruling: tests that acquire real GPUs and poison CUDA state (2026-12-15)

**Found by M1** while running the current repository's whole suite to close a carried item. It explains 23 sonde
test failures that were not a sonde defect, and it exposes a hazard wider than the failures.

## 1. The mechanism, verified by the lead from the files

- `tests/test_orbit_v2_resume_cuda.py` line 24 declares a **module-scoped** fixture which at line 30 calls
  `G.acquire_gpu("test_orbit_v2_resume_cuda", wait=False)`.
- `sentinel/core/gpu.py` line 225 does `os.environ["CUDA_VISIBLE_DEVICES"] = str(g)` **inside the running process**.
- From then on `torch.cuda.is_available()` returns True while CUDA cannot initialise, so every later CPU fit in the
  same interpreter dies inside `torch.optim.Adam`'s `_cuda_graph_capture_health_check` with "no CUDA-capable device
  is detected".
- `tests/` sorts `test_orbit_*` before `test_sonde_*`, so **every sonde training test in a full run fails after it.**

**M1's control is what makes this a finding rather than a theory:** with `SENTINEL_GPUS=99` the helper refuses, the
orbit test skips, and 7 of 7 previously failing sonde tests pass in the same session.

## 2. The hazard is wider than one test

1. **Four test files call `acquire_gpu`:** `test_orbit_v2_resume_cuda.py`, `test_core_gpu.py`, `test_sonde_v2.py`
   and `test_hydromet_r3_fast.py`. This is not one careless fixture.
2. **`sentinel/core/gpu.py` has no release function and no environment restore of any kind.** The lead searched for
   one: there is no `release`, no `__exit__` and no `environ.pop("CUDA_VISIBLE_DEVICES")`. The flock is released by
   process exit and **the environment mutation is never undone**. So the poisoning is not a bug in the test; it is
   the documented behaviour of the helper, used in a context that cannot tolerate it.
3. **A test took a real GPU for six minutes.** M1 disclosed, unprompted, that through this fixture its test process
   held the **GPU-4 lock from 10:28:31 to 10:34:48**, about 0.1 GPU-h, with no CUDA context created because
   initialisation failed. That disclosure is the standard; the hold is the problem.

## Ruling

4. **No test acquires a real GPU.** For the remainder of round 4, in every workstream, a test that needs
   `acquire_gpu` monkeypatches it or is skipped. A test suite competes for a shared resource that eight people use
   and that this project reaches only through the lock helper; it must not hold a card to prove a code path.
5. **`acquire_gpu` is not changed under a live round without its own entry.** It is reached by production code
   across workstreams, and editing it to restore the environment is a behavioural change to every runner. It is
   recorded here as a defect — **a function that mutates process-global state and offers no way to undo it** — and
   fixed under its own entry, test and review, not as a side effect of a test fix.
6. **The orbit test is its owner's to fix**, by monkeypatching the helper or marking the test so it is excluded from
   CPU-only full runs. M1 was right not to touch another workstream's file.
7. **Until it is fixed, a whole-suite result is not evidence about sonde**, or about any workstream whose tests sort
   after `test_orbit_*`. Any review quoting a full-suite failure list states whether that fixture ran. This is the
   third stale-or-contaminated-evidence finding today, after the a22 staging tree and tree21.

## 3. A correction to M1's reading, with evidence

8. **`sentinel_runs/orbit/v3/m2l_power` is NOT test-written state.** M1 suggested a test may have written real state
   there at 2026-12-14 21:36, inside the reviewer's window. The lead checked: the directory holds one file,
   `binding_mde.json`, mode 0444, whose sha256 is **`f0a6065f86d37270…`** — **exactly the sha cited in the Orbit
   Test-L HOLD determination**. It is the genuine binding-MDE record from run `690d216bc80f` under code pin
   `b5b32ef2f824`, stamp `cddc86c7667e`, and **20 registry rows cite that directory**.
9. **So those 60 `orbit_r3_m2l_power` errors are the guards working correctly**, refusing because a real pinned
   artefact exists, which is what they are for. The same reading applies to the 74 `microbe_ea_*` / `microbe_ssb`
   errors: `microbe/test_looks` holds the spent NEON look. **A guard that refuses because real state exists is not a
   failure, and a full-suite run in a tree that carries real state will always show them.**
10. M1 flagged it as a possibility rather than a conclusion, which was correct; the lead resolved it rather than
    leaving a suspicion of test contamination standing against Orbit's freeze.

## 4. The counts guard and revision 4

11. **F1–F4 are already ruled**, in row `13a381d9c627` with erratum `ed19854a69e4`, sent before this report arrived.
    **They fold into revision 4, not a revision 5.** The amendment is not stamped, so there is nothing to amend.
12. **The guard's scratch build is accepted as evidence, not as code:** 31 tests passing on synthetic blocks in
    `tmp_path` with a fixture asserting the real tier is never touched, and **16 of 16 mutants killed**. The one that
    mattered is M16, a whole-file read followed by a column select, which **survived the first pass** and was killed
    only after M1 added a projection spy requiring every `read_table` call to carry an allow-listed `columns=`.
    A mutant that survives and is then killed by a test written for it is worth more than sixteen that never
    survived.
