# M3 SENTINEL-Microbe: refusal audit row, NEON pin `52334f124db3` and England re-pin `028af755c1c1`

- **Reviewer:** independent and read-only.
  - Nothing was edited except this file.
  - No registry row was written and nothing was fitted.
  - No label was read.
- **Pins under review:**
  - NEON pin `52334f124db3`, registered 2026-12-09T07:06:59Z, 45 files.
  - England re-pin `028af755c1c1`, registered 07:07:02Z, 61 files.
  - Both carry `testlook.py` `80d828ca76a4…`.
- **Compared with:** NEON `0d9282d717af` and England `3f283c380f95`, through my hash-checked copies of both.
- **Times:** every time below comes from `date -u` output or from `stat`. This file's write time is its file-system modification time.

## Verdict: PASS (both pins)

| Check | Result |
|---|---|
| The refusal fires on a mismatch AND on a hash error; no raw `SyntaxError` escapes | PASS |
| Exactly one `scoring_refused` row per refusal; no scoring row, no `mark_scored`; `--rescore-from-saved` still passes | PASS, shown end to end by my probe |
| A failed audit write still refuses | PASS |
| The tests fail on `0d9282d717af` | PASS: the 3 new tests and both cases of the changed order test fail, 5 in all |
| England's own setup-metric list and behaviour unchanged, apart from the re-pinned `testlook.py` | PASS |
| Fit modules unchanged; I-08 unchanged | PASS |

## The pins

**NEON `52334f124db3`.**
- Against `0d9282d717af`, no file was added or removed. Four files changed:

  | File | Lines added | Lines removed |
  |---|---|---|
  | `sentinel/models/microbe/testlook.py` | 26 | 10 |
  | `scripts/eval/microbe_final.py` | 1 | 1 |
  | `tests/test_microbe_testlook.py` | 60 | 1 |
  | `scripts/eval/microbe_code_pin.py` (strings only) | 7 | 3 |

- `extra.supersedes` starts with `0d9282d717af` and keeps the earlier chain.
- **Unchanged:** the 11 fit modules and the data pins.
- **Tree:** equal to the pin at 07:07:07Z and at 07:31:25Z. My copy was taken at 07:07:16Z, with all 45 files hash-checked.

**England `028af755c1c1`.**
- Against `3f283c380f95`, only two files changed: `testlook.py`, now the NEON pin's version, and the code-pin script's strings.
- **Unchanged:** `testlook_ea.py` and the driver; all 16 England fit modules (`microbe_ea_final.FIT_MODULES`); the data pins.
- **I-08:** `feecbc87…` and `72e0e7f4…`, unchanged in the pin and on disk.
- **Tree:** equal to the pin at 07:10:58Z and at 07:31:25Z. My copy was taken at 07:12:01Z, with all 61 files hash-checked.

## The change: `testlook.recheck_scoring_code(freeze, root=None, look=None)`

**The hash and the refusal.**
- The hash is computed inside `try`. A failure there becomes `reason="hash error"` with its error text; a different hash becomes `reason="mismatch"`.
- Either way the function raises `ProtectedDataError("scoring refused (…)")`. A raw `SyntaxError` can no longer escape.
- On `0d9282d717af`, the error escaped unaudited, though it still refused.

**The audit row.**
- With `look` given, one row `_log(look, "scoring_refused", 1.0, reason, expected, actual, error)` is written before the refusal.
- The write sits inside `try/except Exception: pass`, so a failed audit write never stops the refusal.
- `main` now passes `look=a.look` on both the claim path and the rescore path. The call is still immediately before `score`.

**The rescore stays open.**
- `SETUP_METRICS` gains `scoring_refused`, so `assert_no_scoring_rows` (the rescore gate) and `scoring_labels` ignore the row.
- Nothing is scored, `mark_scored` is not reached, and `SCORED.json` does not exist.
- The rehearsal script calls `recheck_scoring_code(fr)` without `look`, so it writes no audit row; it runs in its sandbox anyway.

## Tests

| Run | Code | Result | Time (UTC) |
|---|---|---|---|
| The 3 new audit tests and the changed main-order test (2 cases) | `0d9282d717af` with the new test file | **5 FAIL**: the 3 audit tests on the missing `look=` argument; the order test on substance (no audit row before the refusal) | 07:07:34–07:07:38 |
| My probe `r1probe/test_rr_probe.py` (see below) | `52334f124db3` | **passed** | 07:07:48–07:11:52 |
| `test_microbe_testlook`, `_i05`, `_geo_look`, `_event_maps`, `_prefit_look` | `52334f124db3` | **62 passed**, no failure | 07:12:01–07:19:37 |
| `test_microbe_ea_testlook`, `test_microbe_ea_final` | `028af755c1c1` | **60 passed**, no failure | 07:19:37–07:29:01 |

**What my probe does.** It runs in the end-to-end SSB sandbox:
- It seals a look, then refuses twice: once on a mismatch, once on an unparseable entry point under a scratch root.
- Exactly two `scoring_refused` rows exist afterwards, with reasons "mismatch" and "hash error".
- There is no `SCORED.json`, and `assert_no_scoring_rows` passes.
- The scoring half of the rescore then runs in full, writing each of `hm3_targets_passing`, `hm3_label_eligible` and `hgeo_targets_passing` once, and `mark_scored` writes `SCORED.json`.

So `--rescore-from-saved` is not closed by the audit rows.

**Other checks.**
- **Order test:** it now asserts that the hash and then the audit row are the last two calls, and that neither `score` nor `mark_scored` runs. This holds on both the claim path and the rescore path.
- **Failed audit write:** `test_audit_a_failed_audit_write_never_stops_the_refusal` checks that a failing `_log` still raises "scoring refused".

## England unchanged

- **Its own guard lists.** `testlook_ea` keeps its own `SETUP_METRICS` (`USED_METRICS + PRE_LOOK_METRICS`, line 75) and does not read `testlook.SETUP_METRICS`. Nothing else in `sentinel/` or `scripts/` reads it either.
- **Its own re-check.** England uses its own `microbe_ea_final.recheck_scoring_code`, which records and never refuses (verified in `microbe_ea_e1a_fix_verify_20261209.md`).
- **Only two names changed.** Comparing the top-level definitions of the two `testlook.py` versions, only `SETUP_METRICS` and `recheck_scoring_code` differ. England uses neither.

## Hashes

Both scoring hashes moved again, because `testlook.py` is in both sets:
- NEON: `0aa7c626…` over 68 files.
- England: `201aa7d1…` over 57 files.

That is expected, and it comes before the NEON candidate is generated. The edit hold therefore has to start no later than the candidate, as M3's E75 rule says.

## Scratch

Everything is under `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/`:
- **Copies of the code:** `rrnew/` (`52334f124db3`), `rrfb/` (`0d9282d717af` with the new tests) and `ea5new/` (`028af755c1c1`).
- **Probe:** `r1probe/test_rr_probe.py`.
- **Diffs:** `n4v/diff_52334f124db3/`.
