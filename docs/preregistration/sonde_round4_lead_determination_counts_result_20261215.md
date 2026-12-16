# M1 SENTINEL-Sonde, round 4: lead determination on the counts result (2026-12-15)

**The counts row exists. Run 1 of 1, exit 0, one ledger line, three rows.** The lead verified all three from
`results/registry.jsonl` rather than from the workstream's report.

## 1. The result

| variable | row | **G** | threshold | determination |
|---|---|---|---|---|
| `temp_c` | `551c2ea1e8b6` | **67** | 34 | **CONFIRMATORY** |
| `spcond_uscm` | `53805c91e0fe` | **63** | 36 | **CONFIRMATORY** |
| `do_mgl` | `0b3ec9f536cd` | **45** | 53 | **DESCRIPTIVE — leaves the Holm family before the look** |

1. **Holm family size is m = 2.** DO leaves the family before any look, which is the mechanical consequence §2.6
   specifies and not a discretionary exclusion.
2. **Verified from the rows:** `metric = exact_G_rows_ge30`, values 67.0 / 63.0 / 45.0, `g_definition = rows_ge30`,
   `n_files_read = 665` against `n_hourly_files_expected = 665`, `n_pinned_sites = 729`, and **exactly three
   `sonde_r4/newsite_counts` rows in the registry** — one run, as authorised.

## 2. The contested question decided nothing, and that is the right outcome

Which definition binds G was the most argued item of the round. **Every variable lands the same side of its
threshold under all three readings:**

| variable | `rows_ge30` (bound) | `rows_ge1` | planning | threshold |
|---|---|---|---|---|
| `temp_c` | 67 | 68 | 74 | 34 — passes under all |
| `spcond_uscm` | 63 | 63 | 70 | 36 — passes under all |
| `do_mgl` | **45** | **46** | **47** | **53 — fails under all** |

3. **DO is short by 6 to 8 units whichever reading is used, so its exclusion is robust to the definition rather than
   an artefact of it.** The S1b sensitivity agrees at 63 / 59 / 36 on a 597-site population.
4. **This is what the discipline is for, and M1's framing of it is adopted.** Three revisions were spent on the
   expectation and a ruling fixed `g_definition` before any count was seen — and the result turns out not to depend
   on the choice. **That could not have been known in advance, which is precisely why the binding had to come first.**
   A rule that only matters when it changes the answer is a rule nobody can trust when it does.

## 3. TWO REQUIRED DISCLOSURES ARE MISSING FROM THE ROWS

The lead checked every field of row `551c2ea1e8b6` — `notes` and all fourteen `extra` keys — and searched the whole
serialised row:

| required disclosure | present on the row? |
|---|---|
| the snapshot is **not a content hash** (F1) | **yes** — in `notes` and `snapshot_is_not_a_content_hash` |
| the bound definition of G and the mechanical threshold | **yes** — in `notes` |
| **the guard pins CARDINALITY, not COMPOSITION** | **NO** — "cardinality" and "composition" appear nowhere |
| **one pinned site excluded for having no HUC4 assignment** | **NO** — "British Columbia" appears nowhere |

5. **And the `split` label states the population as 644 where this round's ruling makes it 643.** The field reads
   "M1-H3 new-site primary population (644), counts only". **That is the one place a reader meets G's population, and
   it is the pre-exclusion figure**, which is exactly where the null-HUC4 ruling made disclosure mandatory.
6. **This is non-compliance with two stamped requirements, and it is narrow but real.** The authorisation record
   states "**any counts row produced under this authorisation carries this sentence**" of the scope disclosure, and
   ruling `f04030821d9e` made the exclusion disclosure mandatory "wherever G's population is stated". Neither is on
   the rows.
7. **The counts themselves are not in question.** 67, 63 and 45 are correct, computed under the bound definition on
   the 643-site population — M1's report states 643 and the arithmetic behind it was verified. **What is wrong is
   what a reader of the row alone can see.**

### Remedy

8. **The three rows are SUPERSEDED append-only, with identical values and the complete disclosures**, and the
   superseding rows cite the originals. The registry is append-only; the rows are not edited.
9. **The values are COPIED from the spent run's artefacts and NOT recomputed.** Recomputation would require an
   authorised run and **none remains** — `authorised_runs` was 1 and it is spent. A superseding row that re-measured
   would be a second run wearing a correction's clothes. **The run ledger keeps exactly one line and the guard is not
   invoked again.**
10. **The superseding rows carry, verbatim:** the cardinality-not-composition disclosure from the authorisation
    record; the exclusion sentence — *one pinned site, in British Columbia, carrying an hourly file and two declared
    variables, excluded from G for having no HUC4 assignment*; the corrected population as **643 primary of 729
    pinned, 584 hourly-reachable, over 114 nominal primary HUC4 units**; and everything the original rows already
    carried.
11. **This is a record correction, not a re-run, and the entry says so in `supersedes_reason`.** Anyone auditing
    must be able to see that no second measurement occurred.

## 4. RULING on A1's budget: stop-and-ask is tied to headroom, not to a fixed figure

M1 asked rather than deciding: A1 budgets **33 GPU-h (25–50)** and the 460 cap has **8.9** of headroom at the current
projection, and it proposed stopping and asking if the projection moves past A1's 50 h high.

12. **Its reasoning is right as far as it goes — the headroom is the plan's slack, not unspent capacity, so A1 at
    its point estimate is already inside the plan.** But the proposed trigger is too late.
13. **RULED: A1 stops and asks at the LOWER of its own high and the remaining headroom — which is 41.9 GPU-h, not
    50.** The total point estimate is 451 against a 460 cap, so the projection passes 460 once A1 exceeds
    33 + 8.9 = **41.9**. A trigger at 50 fires more than 8 GPU-h after the cap has been breached.
14. **This is the M-1 ruling from the revision-3 review applied to A1 identically**: a line guard that can be
    satisfied while the cap is breached is a trap for whoever is watching the line guards. It was ruled for A7 and it
    binds every line with a high above its remaining headroom. **M1 should check A6 and the rest of Stage 1 against
    the same test** and report any other line whose own threshold sits above the headroom.
15. **The §9 reporting duties stand**: at 25, 50 and 75 % of A1's projection, and before any projection passes 460.

## 5. Accepted without change

16. **Fits only, through the stamped round-3 chain** — ≤2-hour segments, exit-75 resume, `NoCardError` waits, both
    disk floors — with forecasts through **E1 on CPU per §9 and not through entry 24**. M1's choice to write and pin
    a small E1 driver rather than reach for entry 24 is right: entry 24 is superseded for round 4, and reaching for
    a superseded entry because it is nearby is how a stale pin gets exercised.
17. **Fold state verified by M1 from the booster store** — fold 2 at 27 of 285 with 7 partial and 8 missing units,
    258 remaining and matching A1 exactly; fold 3's store absent at 0 of 285, 285 remaining.
18. **M1 credits the reviewer for the composition finding rather than itself**, which is accurate: the reviewer found
    it by asking what revision 6 *stopped* pinning.

## Lesson

**Three revisions were spent fixing which number binds, and the number turned out not to matter.** That is not waste
— it is the only condition under which the answer can be trusted, because nobody could know in advance that DO would
fail by 6 to 8 units under every reading. **A binding chosen before the count is worth having precisely when it
proves not to have been load-bearing**; the same binding chosen afterwards would be worthless even if it were
identical.

And the disclosures: the guard was reviewed five times and the rows it writes were reviewed none. **An artefact that
passes review can still emit a record that does not comply with the rulings that authorised it** — the review tested
the guard's behaviour, and nobody tested its output against the disclosure requirements.
