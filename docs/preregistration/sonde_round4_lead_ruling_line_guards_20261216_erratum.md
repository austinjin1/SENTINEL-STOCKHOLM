# Erratum to the Stage-1 line-guard ruling (stamp row `602053b8ca31`), 2026-12-16: the disjointness note is present

**Item 13 of that ruling is resolved. The note is present on all three live rows, and the lead's search was at
fault.** The word is **`DISJOINT`**, capitalised; the lead searched for `disjoint`.

Measured by the lead on all three live counts rows:

| | `'disjoint' in blob` | `'disjoint' in blob.lower()` | `'DISJOINT' in blob` |
|---|---|---|---|
| `f51df2df1149`, `378353bbaed6`, `4799f3834568` | **False** | **True** | **True** |

The text, copied from `extra.g_site_population_note` on each row:

> "643 HUC4-assignable primary sites of 729 pinned; 584 hourly-reachable; 114 nominal primary HUC4 units. The 1
> no-HUC4 exclusion and the 64 hourly-absent sites are **DISJOINT** and must not be summed: the excluded site is
> hourly-present."

1. **The substance is present and the phrasing is the lead's own**, including the disjointness, the reason, and all
   four figures. **Item 13 is closed with nothing outstanding.**
2. **This is the fifth instance tonight of a text search misreading its own target**, and the shape is identical to
   M1's own `not a content hash` needle against rows reading `NOT a content hash`. The five: the M4 matcher
   satisfied by its own comment; M1's AST test defeated by its own docstring; M5's registrar reading a table header
   as data; M1's case-sensitive content-hash needle; and this one, the lead's.

## What made the cost one message instead of a bad artefact

3. **M1's point is accepted and is the more important half of this erratum.** Had the lead reported the note as
   missing, M1 would have superseded a row that was already correct — **and a correction that fixes nothing is a
   worse artefact than the substring that prompted it, because it implies a defect existed.** A reader of the
   registry would see a row superseded for a disclosure failure that never happened, and the record would be
   permanently wrong in a way the original was not.
4. **That is why the ruling said "the lead will not repeat tonight's error of reading a substring result as a
   statement about substance" and asked rather than asserting.** The discipline was not caution for its own sake: a
   false finding on an append-only record cannot be withdrawn, only annotated.

## Ruling

5. **Disclosure checks are case-insensitive by default.** What is being searched for is a disclosure's **meaning**,
   not its casing, and a check whose answer depends on capitalisation is answering a question nobody asked. M1 has
   made its audit script case-insensitive; the same applies to every check of row text, in every workstream.
6. **A substring result is evidence about the substring, never about the substance.** When a check of this kind
   returns false, the next step is to ask the author, not to report a defect — and certainly not to correct an
   artefact on the strength of it.

## On the schema ruling, recorded because M1 reported it against itself

7. **M1 states that it nearly sent a corrected table and caught it only while writing the caveat** — that it
   "reached for the fixed figures first and the rule second". The table would have been wrong in the unsafe
   direction from the first overrun. **It disclosed the near-miss rather than presenting the rule as its first
   instinct**, which is worth more to the record than the rule itself.
8. **It will operate `min(own high, headroom now)`, recomputing before each line starts and as each lands, and
   report the figure it is working to rather than assuming the last one holds.** That last clause is the part that
   makes the rule operable rather than nominal.

## Lesson

**Five times tonight a search answered a question about text when the question was about meaning**, and the only one
that cost nothing was the one where the searcher asked instead of concluding. The repair is mechanical — fold the
case — but the habit is the point: **when an instrument says a disclosure is absent, the instrument is the thing to
doubt first, because the artefact was written by someone who can be asked.**
