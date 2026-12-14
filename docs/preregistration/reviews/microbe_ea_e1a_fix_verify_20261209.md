# M3 SENTINEL-Microbe, England: E1-a fix verify of code pin `3f283c380f95`

- **Reviewer:** independent and read-only.
  - Nothing was edited except this file.
  - No registry row was written and nothing was fitted.
  - No label was read.
- **Pin under review:** `3f283c380f95` (`microbe_round3/code_pin_ea`), registered 2026-12-09T05:55:39Z, 61 files.
- **Compared with:** `59cf14484b09`, whose verify failed on E1-a only (`microbe_ea_e123_verify_20261209.md`).
- **Times:** every time below comes from `date -u` output or from `stat`. This file's write time is its file-system modification time.

## Verdict: PASS

E1-a is fixed, and nothing else changed.

## Pin and tree

**Supersession.** `extra.supersedes` reads `59cf14484b09; 82c9d633ba4f; 889ac6dba6e1; 962f5f4cc605; 7fd106a8af3b`.

**Changed files.** Against `59cf14484b09`, no file was added or removed. Three files changed:
- `scripts/eval/microbe_ea_final.py`
- `tests/test_microbe_ea_final.py`
- `scripts/eval/microbe_ea_code_pin.py` (strings only)

**Tree.**
- All 61 files equal the pin at 05:56:38Z and at 06:12:56Z.
- My copy of the pin was taken at 05:56:44Z, with all 61 files hash-checked.

## The fix

`microbe_ea_final.py` now has two guards; nothing else in the file changed.

1. **`recheck_scoring_code` never raises.** `EA.scoring_code_sha256()` is wrapped in `try/except Exception`. If the hash cannot be computed, the function returns `{"freeze", "now": None, "match": False, "error": "<type>: <message>"}`. That record reaches the same four places as any mismatch:
   - RESULTS.json;
   - the `h3_added_claims` extra;
   - SCORED.json;
   - on failure, `look_not_scored`.
2. **The call now sits inside the scoring `try`.** Anything that still escapes goes to `score_failed` and `mark_scored_always`.

## Tests

| Run | Code | Result | Time (UTC) |
|---|---|---|---|
| My probe `eaprobe/test_e1_recheck_probe.py` (the hash raises `FileNotFoundError` or `SyntaxError`) | `3f283c380f95` | **2 passed.** After the claim: `predict_and_seal`, the hash, `score`, `mark_scored`; nothing raised. | 05:56:52–05:56:54 |
| M3's 3 new tests (`test_e1_the_recheck_never_raises_and_records_why`; `test_e1_probe_a_recheck_that_cannot_hash_still_scores_the_look`, 2 cases) | `59cf14484b09` with the new test file | **3 FAIL**, each on the raised `SyntaxError` or `FileNotFoundError` | 05:56:54–05:56:57 |
| Mutation: guard 1 removed, guard 2 kept (scratch copy, deleted after) | `3f283c380f95` with the mutation | All 3 new tests **FAIL**. My probe passes on the second guard: the look goes to `score_failed` and is not lost silently. | 05:57:04–05:57:11 |
| Full England suite (12 files) | `3f283c380f95` | **126 passed**, exit 0 (123 earlier + 3 new) | 05:57:16–06:12:51 |

The mutation shows that the new tests require the first guard and do not lean on the second.

## Unchanged

- **NEON pin `0d9282d717af`:** all 45 files equal the tree (05:56:38Z and 06:12:56Z).
- **NEON scoring hash:** `c50667d4514118cd…` over 68 files. It is the same in my copies of `59cf14484b09` and `3f283c380f95` and in the tree.
- **I-08:** `feecbc87…` and `72e0e7f4…` are unchanged.
- **England scoring hash:** it moved from `fd89e36c…` to `7035f038…` (57 files). That is expected, because the driver changed, and no England FREEZE exists yet.

## Scratch

Everything is under `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/`:
- **Copies of the code:** `ea4new/` (`3f283c380f95`) and `ea4fb/` (`59cf14484b09` with the new tests).
- **Probe:** `eaprobe/`.
- **Log:** `eav/suite_3f28.log`.
