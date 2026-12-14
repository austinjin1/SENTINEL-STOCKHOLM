# M3 SENTINEL-Microbe, England: E-1/E-2/E-3 verify of code pin `59cf14484b09`

- **Reviewer:** independent and read-only.
  - Nothing was edited except this file.
  - No registry row was written and nothing was fitted.
  - No England or NEON test-block label was read.
- **Pin under review:** `59cf14484b09` (`microbe_round3/code_pin_ea`), registered 2026-12-09T05:33:15Z, 61 files.
- **Compared with:** `82c9d633ba4f` (stamped `ba0cc0fcbb15`), through my copy of it. Its 61 files were hash-checked equal to that pin at 04:54:27Z and again at 05:34:28Z.
- **Times:** every time below comes from `date -u` output or from `stat`. This file's write time is its file-system modification time.

## Verdict: FAIL, on one point (E1-a). Everything else passes.

**The fault.** The re-check just before scoring can itself raise, and it runs after the seal, outside the `try` that records a failed look.
- An unparseable closure file is enough to trigger it: a shared file caught mid-edit, for example.
- England has no rescore path. The look would be lost: no score, no `look_not_scored` row and no `SCORED.json`.
- E-1 asks for a re-check that records instead of refusing. This one refuses by crashing, with a worse outcome than a refusal.

**The fix is small.** `recheck_scoring_code` must never raise. Either:
- catch `Exception` there and return `{"match": False, "error": …}`, which then reaches all four records as a mismatch does now; or
- move the call inside the `try` around `score`.

Either way, add a test. My probe below can serve as one.

| Check | Result |
|---|---|
| E-1: every England scoring module is pre-imported right after the `python -I` check, before the hash check and the claim; no torch, no TabPFN library | PASS |
| E-1: the pre-scoring re-check records a mismatch in RESULTS.json, SCORED.json, `h3_added_claims` and `look_not_scored`, and does not refuse | PASS for a content mismatch. **FAIL (E1-a)** when the hash cannot be computed. |
| E-2: rows built and checked first; non-finite values listed, never logged; a failed part writes no rows and gets `part_not_scored`; the decision row always written | PASS |
| E-3: `mark_scored_always` never leaves a half-written file | PASS |
| Tests: the 4 new tests fail on `82c9d633ba4f`; the suite passes | PASS: 4 fail; 123 passed |
| Unchanged: NEON pin `0d9282d717af`, the NEON scoring hash (68 files) and I-08's two files | PASS. This pin changes none of them; for the earlier move of the NEON hash, see "Unchanged" below. |

## Pin and tree

**Supersession.** `extra.supersedes` reads `82c9d633ba4f; 889ac6dba6e1; 962f5f4cc605; 7fd106a8af3b`.

**Changed files.** Against `82c9d633ba4f`, no file was added or removed. Three files changed:

| File | Lines added | Lines removed |
|---|---|---|
| `scripts/eval/microbe_ea_final.py` | 126 | 51 |
| `tests/test_microbe_ea_final.py` | 122 | 0 |
| `scripts/eval/microbe_ea_code_pin.py` (strings only) | 9 | 8 |

**Tree.**
- All 61 files equal the pin at 05:34:19Z and at 05:54:38Z.
- My copy of the pin was taken at 05:34:28Z, with all 61 files hash-checked.

## E-1

**Preload.**
- `preload_scoring_modules()` imports every `sentinel` module of `import_closure(EA.CODE_ROOT, EA.ENTRY_POINTS)`.
- `main` calls it on the line after `require_isolated()`, before `EA.load_freeze()` (the hash check) and before the claim.

**My probe, run under `python -I` as the driver requires** (`eaprobe/ea_preload_probe.py`, 05:36:56–05:37:00Z):
- The closure has 43 files and 41 `sentinel` modules. All 41 were loaded after the preload, every one from the tree under test, none missing.
- Neither `torch` nor the TabPFN library was loaded.
- As on NEON, `sentinel.models.chemtox.tabpfn_model` does load. It comes in through the dead branches in `baselines.py:291` and `v4mr.py:385`, and its import-time shim is harmless (see the NEON N-4 verify, note A).
- The England hash covers 57 files. The 8 `sentinel` files beyond the closure come in through `FROZEN_GLOBS`. They are hashed but never imported by the scoring path, so they need no preload.
- M3's preload test runs without `-I`; mine ran with it.

**Recording a mismatch.**
- `recheck_scoring_code(fr)` returns `{freeze, now, match}`. `main` stores it as `fr["_scoring_code_recheck"]` immediately before `score`.
- From there it reaches four places:
  - RESULTS.json and the `h3_added_claims` extra, through `facts`;
  - SCORED.json, through the returned summary and `mark_scored_always`;
  - the `look_not_scored` extra and the failed SCORED.json, through `score_failed`.
- A content mismatch is recorded in each of the four places, and scoring goes on.

**E1-a (required): the re-check can crash the look.**
- **The cause.** `EA.scoring_code_sha256()` recomputes `frozen_files()`, which re-parses every closure file through `TL.import_closure` (`ast.parse`).
- **On a scratch copy of this pin** (05:36:26–05:36:28Z):
  - with `sentinel/eval/metrics.py` made unparseable, the hash function raises `SyntaxError`;
  - with that file deleted, the hash only changes, and that mismatch would be recorded correctly.
- **The exposure.** The call `fr["_scoring_code_recheck"] = recheck_scoring_code(fr)` sits after `predict_and_seal`, outside the `try: score(...) / except BaseException: score_failed(...)` block.
- **My probe** (`eaprobe/test_e1_recheck_probe.py`, 05:35:52–05:35:55Z) mocks `main` as M3's own E-1 order test does, with the re-check raising `FileNotFoundError` or `SyntaxError`.
  - In both cases the calls after the claim are `predict_and_seal`, then the hash, then the exception.
  - Nothing else happens: no `score`, no `score_failed` (so no `look_not_scored` row) and no `mark_scored`.
- **The consequence.** England cannot rescore a sealed look, so the look would be left sealed and unscored, with nothing in the registry to say why.
- **Likelihood.** The edit hold makes this unlikely. But a re-check exists to catch exactly an edit during the look, and here such an edit loses the look instead of being recorded.

## E-2 (`log_rows`)

**How the rows are built.** Each part (`added`, `secondary`, `ton`, `sensitivity`, `ton_label`) builds its rows through `part(name, build)`:
- If building fails, the part writes no rows and goes into `part_failed`.
- A row whose value is not finite is dropped and listed in `rows_not_logged`.
- The part's remaining rows go through `TL.check_rows`. If that fails, the part writes no rows and goes into `part_failed`.

**What is added after the parts.**
- One `part_not_scored` row for each error from `score_parts` and each entry in `part_failed`.
- The decision row `h3_added_claims`, last. Its value is the number of claims; it carries `rows_not_logged`, `parts_not_logged` and the facts.

**When rows are written.** `TL.check_rows(rows)` then runs over every row, and only after that is any row written.

**Why the decision row is always written.** Its value is a count, and its extra passes through `clean()`, which makes keys strings and non-finite values `None`. So the final check cannot fail on it. If it ever did, nothing would be written, and `score_failed` would write `look_not_scored`.

**The TON label.** It is now passed as a bool. `TL.finite` and `log_result`'s `float()` both accept it.

## E-3

- `mark_scored_always` serialises the summary first. On `TypeError` or `ValueError` it writes the error and the summary keys instead. `EA.mark_scored` then writes through `TL._excl_write`, which serialises before it creates the file, so no half-written `SCORED.json` can exist.
- `main` and `score_failed` both use it.
- `RESULTS.json` is serialised with `default=str` before its file is opened.

## Tests

| Run | Code | Tests | Result | Time (UTC) |
|---|---|---|---|---|
| Fail-before: the 4 new tests | `82c9d633ba4f` with the new test file | 4 | **4 FAIL** (see below) | 05:38:18–05:38:22 |
| Mutations on a scratch copy of this pin, restored and hash-checked after | M-a no preload; M-b no re-check; M-c a re-check that refuses on a mismatch; M-d no fallback; M-e no finite filter | — | **each caught**: the E-1 order test catches M-a, M-b and M-c; the E-3 test catches M-d; the E-2 test catches M-e | 05:38:36–05:38:50 |
| Probe E1-a (mocked `main`) | `59cf14484b09` | 2 | **2 FAIL**: the look is left with no score and no failure row | 05:35:52–05:35:55 |
| Full England suite (12 files) | `59cf14484b09` | 123 | **123 passed**, exit 0 (M3 also reported 123) | 05:38:56–05:54:25 |

**Why the 4 new tests fail on `82c9d633ba4f`:**
- Three fail because the new functions do not exist there: the preload test (in its subprocess), the E-1 order test (its monkeypatch of the preload) and the E-3 test (`mark_scored_always`).
- The E-2 test fails on substance: `KeyError: 'vs'` is raised after the earlier rows were already written, so the look is left partial.

## Unchanged

- **NEON pin `0d9282d717af`:** all 45 files match the tree, at 05:34:19Z and at 05:54:38Z.
- **NEON scoring hash:** `c50667d4514118cd…` over 68 files.
  - **This pin does not change it.** It is the same in my copy of `82c9d633ba4f`, in my copy of `59cf14484b09` and in the tree. `microbe_ea_final.py` is not in the NEON set.
  - **It did move once, with the previous England pin.** It is not the value at `0d9282d717af`'s time (`b44daf43…` in my 04:32:25Z copy). `testlook.FROZEN_GLOBS` includes `sentinel/models/microbe/*.py`, so the NEON hash covers England's `testlook_ea.py`, and `82c9d633ba4f`'s N-6 change to that file (04:53:42Z) moved it.
  - **M3 found and logged this** (E75). No recorded NEON hash depended on the old value: the candidate on disk dates from 21:45:55Z and will be regenerated.
  - **I missed it.** My England verify at 05:11Z checked the NEON pin's 45 files but not the NEON scoring hash.
- **I-08:** `microbe_ea_counts_only.py` (`feecbc87…`) and `counts.py` (`72e0e7f4…`) are unchanged, in the pin and on disk.
- **England scoring hash:** it moved from `100df602…` to `fd89e36c…` (57 files). That is expected, because the England driver changed, and no England FREEZE exists yet.

## Notes

- **The edit hold must cover both scoring sets.** That is all 68 NEON files and all 57 England files. The NEON set includes England's `testlook_ea.py`. The hold should run from the NEON candidate until both looks are done (M3's E75 rule).

## Scratch

Everything is under `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/`:
- **Copies of the code:** `ea3new/` (`59cf14484b09`), `ea3fb/` (`82c9d633ba4f` with the new tests) and `eamut3/` (mutations, restored).
- **Probes:** `eaprobe/` (`ea_preload_probe.py`, `test_e1_recheck_probe.py`).
- **Diffs and logs:** `eav/diff_59cf14484b09/` and `eav/suite_59cf.log`.
