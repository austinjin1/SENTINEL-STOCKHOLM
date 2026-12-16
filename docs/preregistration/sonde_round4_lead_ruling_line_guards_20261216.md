# M1 SENTINEL-Sonde, round 4: lead ruling on the Stage-1 line guards (2026-12-16)

**The defect is in seven of nine Stage-1 lines, not in A1 alone, and four lines are unprotected.** M1 found it by
applying the A1 ruling to every line rather than to the one named in it.

## 1. The audit, re-derived by the lead from the stamped §9 figures

Plan 451, cap 460, spent 0.1, **base headroom 8.9**. A line may reach *base headroom + its own point estimate*
before the projection passes the cap:

| line | point | own high | cap trigger | status |
|---|---|---|---|---|
| A1 | 33 | 50 | **41.9** | tied by the A1 ruling |
| A2 | 6 | 12 | 14.9 | safe — its high is below the trigger |
| **A3** | 11 | 25 | **19.9** | **UNPROTECTED — fires 5.1 GPU-h past the cap** |
| **A4** | 18 | 35 | **26.9** | **UNPROTECTED — 8.1 past** |
| **A5** | 10 | 22 | **18.9** | **UNPROTECTED — 3.1 past** |
| A6 | 24 | 48 | 32.9 | tied by M-2 |
| A7 | 30 | 90 | 38.9 | tied by M-1 |
| **A8** | 54 | 75 | **62.9** | **UNPROTECTED — 12.1 past, the worst** |
| A9 | 4 | 4 | 12.9 | safe |

1. **Every figure independently reproduced by the lead.** Four lines — A3, A4, A5 and A8 — have their own
   stop-and-ask set above the point at which the projection breaches the cap. **A8 would not fire until 12.1 GPU-h
   past it.**
2. **Only A2 and A9 are genuinely safe, and only because their highs are small.** That is not a design property; it
   is an accident of two lines being cheap.
3. **The lead ruled A1 and named A1.** M1 was told to check the rest and did, which is the only reason this is a
   finding rather than six latent traps. **A ruling that fixes the instance it was handed is a ruling that has been
   applied once, not a rule.**

## 2. RULING: all nine lines are tied to the headroom, recomputed — not to new fixed figures

4. **The guard for every Stage-1 line is `min(own high, headroom now)`, recomputed as lines land.** Not a per-line
   constant, and not the figures tabulated above.
5. **M1's caveat is the reason, and it is adopted as the operative part of this ruling.** Each trigger above holds
   **every other line at its point estimate**, so they are **upper bounds that tighten whenever any line overruns**.
   Two lines overrunning move every remaining line's trigger down. A table of fixed triggers would therefore be
   wrong the moment the first line exceeded its estimate — **and it would be wrong in the unsafe direction**, which
   is exactly the failure the A1 ruling was written to close.
6. **This is what §9's own headroom definition already requires**, as M1 observed: headroom is defined as the cap
   minus spent minus the point estimates of every unfinished line. The guards were simply never bound to it.
7. **The three already-tied lines stay tied** — A1 by this round's ruling, A6 by M-2, A7 by M-1 — and are now
   instances of the general rule rather than exceptions to a fixed table.
8. **No line's own high is raised or lowered.** The highs are the plan's; this ruling only prevents a line from
   running past the cap while its own guard reports compliance.
9. **M1 reports before any projection passes 460**, as §9 requires, and at 25, 50 and 75 % of each line's
   projection. For A1 that is **8.25 GPU-h** at the first checkpoint and a stop-and-ask at **41.9**, not 50.

## 3. The superseded counts rows are ACCEPTED

10. **Verified by the lead from the registry, not from the report.** Seven `sonde_r4/newsite_counts` rows: three
    originals now superseded (`551c2ea1e8b6`, `53805c91e0fe`, `0b3ec9f536cd`, 13 extra keys each), three successors
    (`f51df2df1149`, `378353bbaed6`, `4799f3834568`, **20 extra keys each**), and the determination row.
11. **Values unchanged at 67 / 63 / 45**, and all required disclosures now present on every live row: the
    cardinality-and-composition sentence, "British Columbia", `g_site_population_primary`, 643, 584, 114, and the
    NOT-a-content-hash statement. **"population (644)" is gone from all three.**
12. **Nothing was recomputed, and the structure makes that checkable rather than a promise.** The fix script imports
    only `paths` and `log_result`; it never imports `newsite_counts`, never calls `count_block`, never touches the
    tier and never appends to the ledger — which **still holds exactly one line**. Values *and the whole
    `aggregates` dict* are byte-identical between each original and its successor.
13. **One item to resolve, and the lead is deliberately not asserting it is missing.** A literal search for the word
    "disjoint" returns **false on all three** live rows, while M1 reports having added a disjointness note. Either it
    is phrased in other words or it is absent — **and the lead will not repeat tonight's error of reading a
    substring result as a statement about substance.** M1 confirms which, and in what words.

## 4. M1's own text-search misread, recorded because of its direction

14. **Its first audit pass flagged the content-hash disclosure as missing, on a case-sensitive needle for "not a
    content hash" where the rows say "NOT a content hash".** The disclosure was there throughout. That is the fourth
    text-search misread tonight — **and the first to produce a false alarm rather than a false pass.** The safer
    direction, the same defect, and worth recording precisely because the direction is what made it harmless.

## 5. The halt

15. **M1 accepted the correction without qualification** and recorded that discharging a condition and clearing a
    lead instrument are two different acts. **Nothing is reversed and nothing is held against it**: the conditions
    were genuinely discharged, the halt was renamed rather than deleted with a `.why` note beside it, and
    `cv_chain.STOP` was correctly left in force.

## Lesson

**The lead ruled on the line it was shown.** A1 was the line M1 happened to be about to run, and the ruling fixed
A1 — leaving six lines with the identical defect, four of them unprotected, one by 12.1 GPU-h. **When a defect is
found in an instance of a schema, the ruling belongs to the schema**; and the fix is not a corrected table but a
rule that recomputes, because a table of thresholds derived from today's headroom is wrong as soon as anything
overruns, in the direction that lets a cap be breached quietly.
