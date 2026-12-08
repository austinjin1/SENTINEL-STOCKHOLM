# Round 3: addendum 01 to the E1 correction (lead, 2026-12-08)

**Adds to:** `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part2_E1_correction.md` (sha256 `0363bf27ca01e556…`).

**Why it exists.** The focused re-review of M2's v1 look candidate (`docs/preregistration/reviews/orbit_v1_focused_rereview_20261208.md`, R2) found that two records cite the E1 correction as superseding two earlier rules, but the correction file never names them. Those records are binding row `84843641c426` and the `SKIP_METRIC` docstring in `scripts/eval/orbit_test.py`. This addendum states both supersessions explicitly. It changes no rule of the E1 correction, and it requires no code change.

## What the E1 correction supersedes

The E1 correction requires one thing of every look that registers through it (M2's v1 look and its Test-S look): a skipped or undefined cell gets no metric row. It is listed, with its kind and its reason, in the single `n_skipped_cells` row of that scoring run.

**1. Protocol §9b item 8, the `event_track_run = 0` recording.**
- **Superseded:** an event-track error (prediction or scoring) is no longer written as `event_track_run = 0`. It is a declared skip of kind `event_track_not_run`, with the error as its reason, in the `n_skipped_cells` row.
- **Why:** a 0 standing in for "not run" is a number standing in for a status, which E1 correction points 3 and 4 forbid.
- **Unchanged in item 8:** the event-track error never aborts the look, and the (A) results are still sealed and scored. The other bullets of item 8 stand.

**2. R-06's `cell empty` row** (`docs/preregistration/orbit_arch_v2_lead_rulings_03.md` §6).
- **Superseded:** an empty cell is no longer registered as a separate `cell empty` row. It is a declared skip of kind `cell_empty` in the `n_skipped_cells` row.
- **Unchanged:** R-06's principle. An empty cell is recorded in the output and never vanishes.

Everything else in the E1 correction, and in part 2 E1 and E2, stands.
