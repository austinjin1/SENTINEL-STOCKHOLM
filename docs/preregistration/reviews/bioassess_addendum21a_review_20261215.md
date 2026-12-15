# Independent review: M5 SENTINEL-Biota round 3, STAGED code-pin entry addendum_21a

**Date:** 2026-12-15, 03:03–03:15 EST (times from `date` on the host).

**Reviewer:** the independent reviewer of addenda 10–21. Governing documents: this reviewer's §4 items C1–C7, the C7 ruling 03fb2d163abd, the published-only rulings cd0b3e328877 / da4d6bb7c3a4, and lead rulings §2.3.

**Read-only.** Only this file was written. All tests and mutations ran in scratch copies (`tree21a`, `tree21a.noFix`, `tree21a.mut`) under the CPU rule, never on repository files. No registry row was written, nothing was fitted, and no French test-block label was read.

**Object:** the staging tree `sentinel_runs/bioassess/round3/a21a_stage`. The entry is not yet registered. The four staged files match M5's list byte for byte:

| File | sha256 | |
|---|---|---|
| `scripts/eval/bioassess_f_fdev.py` | `c6e2502ff9bf…` | one line added |
| `scripts/eval/bioassess_r3_register_codepin_21a.py` | `b8cae53d63f8…` | new |
| `tests/test_bioassess_r3_a21a.py` | `8e9ea7402a76…` | new |
| `docs/preregistration/bioassess_round3_addendum_21a.md` | `3722fd892eb0…` | new, before the pin table |

Everything else in the tree equals the repository, including `bioassess_f_final.py` `5ff7ba9b…`, `bioassess_f_ukdev.py` `d3496fab…` and `tests/test_bioassess_r3_a21.py` `bfee3f15…`.

## Verdict: **PASS**

The entry may be registered from these bytes. The defect is real, the fix is correct and minimal, and the new test is the end-to-end test addendum_21 lacked.

## 1. The defect is confirmed in production

The three production logs of 2026-12-15 02:54 (`fdev_r3/lookcmp_F-A.log`, `_F-T`, `_F-Z`) each carry the same traceback:

```
File ".../scripts/eval/bioassess_f_fdev.py", line 1472, in stage_look_comparators
    spec.loader.exec_module(FN)
File ".../scripts/eval/bioassess_f_final.py", line 112, in <module>
    @dataclass
File ".../python3.11/dataclasses.py", line 712, in _is_type
    ns = sys.modules.get(cls.__module__).__dict__
AttributeError: 'NoneType' object has no attribute '__dict__'
```

`dataclasses._process_class` resolves `KW_ONLY` through `sys.modules[cls.__module__]`, which is `None` for a module that was never registered. The abort is at the import, before the write: no `look_comparators_*.json` exists anywhere under `sentinel_runs/bioassess/round3`. Nothing partial was produced and no comparator was chosen.

## 2. The fix

One line in `stage_look_comparators`, before `exec_module`:
```python
sys.modules[spec.name] = FN          # addendum_21a: dataclasses resolve their annotations through sys.modules
```
Nothing else in the diff. The pattern matches the precedent already in the repository, `bioassess_f_g4.py` L197.

| Check | Verdict | Evidence |
|---|---|---|
| The stage now runs | **PASS** | The 2 new tests pass on `tree21a`; with the 10 a21 tests, 10 passed. |
| It fails on addendum_21 | **PASS** | On `tree21a.noFix` (the repository's fdev) the end-to-end test fails with the same `AttributeError`; the refusal test passes, since that path always worked. |
| The line is load-bearing in position and in name | **PASS** | A2 (registered after `exec_module`) and A3 (registered under another name) are both killed. |

## 3. M5's two questions

**Does the end-to-end test assert on the written file, or only on the return code?** On the file. The helper reads `look_comparators_<track>.json` from disk and returns its parsed content; the test asserts `rc == 0 and out is not None`, then the chosen variant per target, the listed comparators per target, the per-target comparator per metric, `tied_within_0.002` on every cell, the families, the track, the confirmatory targets, `pre_review`, the code pin and the C7 disclosure. Mutation **A4**, which returns 0 and writes nothing, is **killed**, so the file assertion, not the return code, carries the test. The fixture also exercises the real logic: a descriptive model scoring 0.90 is excluded, a family variant tie is resolved, a target without MEMLM still gets a comparator, and the per-metric choice differs between the two metrics.

**Does any other stage in the entry chain have only refusal-path coverage?** For the French runner:

| Stage | Direct test calls | Note |
|---|---|---|
| `design`, `refs`, `ma`, `table`, `region_offset` | 2, 20, 8, 22, 3 | covered |
| `look_comparators` | 1 before 21a, the refusal | **this defect**; 21a adds the working path |
| `variant_plan` | 0 | dead code: its first statement raises `SystemExit`, dropped under cd0b3e328877 / da4d6bb7c3a4. No risk. |
| `decide` | 0 | no stage-level test, but it ran to completion in production at 02:53 (`decide.log`, with the G6 record), so the "never executed" class does not apply to it. Its inner `decisions()` is covered by a20a. |

So `look_comparators` was the only live stage with refusal-only coverage, and 21a closes it.

## 4. "Nothing else is affected"

Verified, for the M5-F chain:
- Among the spec-loaded M5-F modules, only `bioassess_f_final.py` defines a `@dataclass`. `fdev`, `ukdev`, `memlm_fdev`, `chunk_plan`, `g3` and `g4` define none, so an unregistered load of them cannot raise this error.
- The only unregistered load of `bioassess_f_final.py` was this stage. `bioassess_f_g4.py` already registers its target. `ftestlook.py` and `bioassess_r3_register_codepin.py` name the file only as a pinned path string.
- `decide`, the references tables and the candidate tables never load that module, so every gate, table and decision file produced under addendum_21 stands.

## 5. Tests and mutations (scratch only)

- **a21a + a21 tests on `tree21a`:** 10 passed.
- **Every `tests/test_bioassess*.py` file (30 files) on `tree21a`:** the only failure is the known scratch-registry artefact `test_the_real_stamp_row_passes_the_guard_and_names_both_files`.
- **Mutations: 8 of 8 applied were killed.** A1 the registration line removed; A2 registered after `exec_module`; A3 registered under another name; A4 returns 0 but writes nothing; A5 the D-4 disclosure dropped; A6b the pre-review stamp dropped; A7 the confirmatory targets dropped; A8 the stage reads the candidates table instead of the references table. All files were restored byte-identical afterwards.

## 6. Registry state

- Addendum_21 is row `b029f2f5a9e2` (2026-12-15T04:31:50Z, `pre_review` true, 270 files) and is stamped by the lead as `f311133c6ed9`. The stamp pins `bioassess_f_final.py` `5ff7ba9b…`, `tests/test_bioassess_r3_a21.py` `bfee3f15…`, the entry `f2da4034…` and this reviewer's a21 review `10df8159…`, which equals that file's current hash.
- The a21 row pins `bioassess_f_fdev.py` at `b06d13e6…`, the pre-fix byte string. Addendum_21a's `c6e2502f…` supersedes it, as the entry says.
- The registrar chains on `bioassess_r3_register_codepin_21.py` and adds the entry, the new test and the governance documents in the established pattern.

## 7. Non-blocking observations

1. **The same pattern remains unregistered in three other M5-F loads:** `bioassess_f_final.py` L170 (→ fdev), `bioassess_f_chunk_plan.py` L35 and `bioassess_f_memlm_fdev.py` L95. They work today only because `bioassess_f_fdev.py` defines no dataclass. The day one is added they break the same way. Worth the same one line, or a shared loader, as a backlog item. None of them is broken now, and `final → fdev` is exercised in production and in tests.
2. **The registration is never removed,** so `sys.modules["bioassess_f_final"]` persists for the life of the process. This is harmless here, since each caller keeps its own module object and the stage process exits after one track, and it matches the `bioassess_f_g4.py` precedent.

## 8. Conditions

- Register exactly the four bytes listed above; the entry document is `3722fd89…` before the pin table is appended.
- After registration, confirm that `extra.files` gives `bioassess_f_fdev.py` = `c6e2502f…` and `tests/test_bioassess_r3_a21a.py` = `8e9ea740…`.
- Re-run `look-comparators --track T` on all three tracks after installation, and check that each writes its `look_comparators_<track>.json` with `tied_within_0.002` on every per-target comparator. The a21 condition stands: the stage runs only after G4, from the references table, never from a table holding a candidate.
