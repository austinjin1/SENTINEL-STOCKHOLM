# Timing note on `microbe_neon_y1_verify_20261208.md`

**Written:** right after `date -u` printed 2026-12-08 21:40:25Z.
**Author:** the reviewer who wrote that file.

## What was wrong

The file's header says "Date: 2026-12-08, 21:03–21:15Z". The end time, 21:15Z, was an estimate I wrote before saving the file, and it is wrong.
- The file was saved at **21:12:09Z** (file time).
- The last command of that task ran at **21:12:13Z** (`date -u`).

**The correct span is 21:03:34Z to 21:12:13Z, with the file written at 21:12:09Z.** The verdict and every finding are unchanged.

## When each check ran

The start times below come from the `date -u` or `uptime` output printed in my command history. The end times come from the modification times of the files each step wrote. This filesystem does not record birth times, so a step that printed no time is bounded by the recorded times around it. Nothing below is estimated.

| Step | Started | Ended |
|---|---|---|
| Pin diff of `cdd7cd0b6970` and `fdc37cc47896`; tree check (33 equal) | 21:03:34Z (`date -u`) | the same command |
| Unified diffs of the three changed files | after 21:03:34Z | before 21:04:05Z |
| `tests/test_microbe_prefit_look.py` on the current tree (14 passed, 10.86 s) | 21:04:05Z (`uptime`, 16:04:05 EST) | 21:04:17Z (`y1/now.log`) |
| `test_y1` on `cdd7cd0b6970`'s `prefit_look.py` (fails), then on the mutant without the refusal (fails) | 21:04:35Z (the fail-before tree written) | after 21:04:43Z (the mutant's pytest folder), before 21:05:09Z (the next scratch file) |
| Real D01 check against the pinned code (accepted, 16 frames) | between 21:04:43Z and 21:05:09Z, in the background | 21:09:09Z (`y1/b2_real_pin.log`). `date -u` showed it still running at 21:08:13Z and done at 21:09:11Z |
| Synthetic exercise against the pinned code (accepted, 22 frames; 6 faults refused) | after 21:09:11Z | 21:11:28Z (its last output) |
| `microbe_neon_y1_verify_20261208.md` written | | 21:12:09Z (file time) |
| Final tree check (33 equal to `fdc37cc47896`) | 21:12:13Z (`date -u`) | the same command |

The other times stated in that file are taken from recorded sources, and are correct:
- 21:03Z for the tree check;
- 12:51:50Z for the `prefit_look.py` edit (its file time);
- 12:52:20Z for the pin row;
- 12:51–14:35Z for the 39 units (from the manifests' `written` fields).

## The same error in `microbe_ea_xfix_recheck_20261208.md`

Its header says "12:48–13:25Z (07:48–08:25 EST)". The end time is again an estimate that comes after the file was written.
- **Start:** `date -u` printed 12:48:01Z at the start of that task.
- **The last runs ended at:**
  - the reversion harness, 13:21:01Z (`xfix/revert_x.log`);
  - the final tree check, 13:21:09Z (`date -u`).
- **The file was last written at 13:22:40Z** (file time, after one edit).

**The correct span is 12:48:01Z to 13:22:40Z.** Every other time in that file comes from a recorded source, and its verdict and findings are unchanged.

`microbe_neon_bfix_recheck_20261208.md` ("07:53–08:55Z") is consistent with its record: `date -u` printed 07:53:11Z, and the file was last written at 08:55:33Z.

From now on, every time I write is taken from `date` at the moment of writing.
