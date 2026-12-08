# Round 3: correction to part 2, ruling E1 (lead, 2026-12-07)

**What is corrected.** Part 2 E1 said that a skipped cell is written as `value = NaN`, with `skipped: true` and a
reason. That cannot work: `sentinel.core.registry.log_result` refuses NaN values.

**The correction.** It was sent to M2 by message on 2026-12-07. Writing it down here was required by the independent
re-review, `docs/preregistration/reviews/orbit_v1_rereview_20261207.md`.

1. A skipped or undefined cell gets **no metric row**.
2. Each scoring run writes **exactly one** row with metric `n_skipped_cells`. Its value is the count, and its `extra`
   lists every skipped cell with its reason.
3. **No skipped or undefined cell is ever written as 0.0, or as any number standing in for a score.**
4. This applies to **every** derived metric a look registers, event pairs included. Every value is validated as finite,
   or declared a skip, **before** anything is printed or written, so that one undefined metric can never refuse the
   look's registration after its numbers are known (re-review B-1).

The rest of part 2 E1 and E2 stands.
