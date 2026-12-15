# M1 SENTINEL-Sonde, round 4: lead ruling on the counts-guard spec defects F1–F4 (2026-12-15)

**Why this exists.** The lead directed M1 to build the counts-only guard in a scratch copy **before** the amendment
was stamped, on the reasoning that a specification defect surfaces when you try to implement it. It did: four places
where §2's text cannot be enforced as written. **No count has been computed and no authorisation record, run or row
exists**, so every ruling below is made blind to the numbers it governs, which is the only condition under which the
lead may choose at all.

M1 also reported that refusals 5 and 7 — the two the lead required restored or resolved — **are** enforceable as
written: 7 uses the verbatim open-claim definition, and 5 resolves sites only from the sha-pinned list and never by
listing a directory. The lead's M-4 and M-5 stand unchanged.

## F1, refusal 8: the content pin cannot be re-verified before and after

**The defect, and it is the serious one.** `newsite_guard.content_sha256` lists all three tier directories and reads
every file end to end. Those directories are mode **0300**, so listing is impossible — and `glob` on an unreadable
directory **returns nothing without raising**. A literal implementation would therefore hash an empty list and
report success. It would also break refusal 2 (hourly only), refusal 1 (whole-file bytes include value columns) and
the just-in-time single-file unlock. `manifest.json` carries only the aggregate pin, with no per-file shas.

**A check that passes by finding nothing is worse than no check**, because it reports assurance it never obtained.
This is the day's "zero from an unexercised checker" in a new costume: a hash of nothing.

### Ruling

1. **The by-name `os.stat` snapshot is ACCEPTED as refusal 8's check**: mode, size and `mtime_ns` for every
   pinned-site file across all three tiers, plus the sha256 of the two readable files (`manifest.json`,
   `integrity.parquet`), compared before and after. Nothing is listed and nothing is read.
2. **It is disclosed for what it is, in the amendment and beside any counts row: NOT a content hash.** It detects a
   change of mode, size or mtime and would not detect a content change that preserved all three. That is adequate
   against the threat it guards — modification by this run — and inadequate against a deliberate forgery, and the
   text says so rather than implying a content check.
3. **The vacuity trap is closed by assertion, not by hope.** The snapshot derives its expected file list from the
   **sha-pinned site list** and **refuses if the observed count is zero, or differs from the expected count**. A
   snapshot that finds no files fails; it does not pass. A test plants an empty result and asserts refusal.
4. **The authoritative content verification stays with the look's own scorer, under its claim**, where reading is
   legitimate. The amendment says that the guard's check does not discharge it.

## F2, refusal 3: "no footer access" is not literally achievable

Any parquet reader must parse the footer to locate column chunks, including the `read_table(path, columns=…)` that
refusal 3 itself prescribes.

5. **M1's wording is ACCEPTED verbatim:** "creates, returns or logs no footer, metadata, schema or statistics
   object; the reader's internal footer parse is unavoidable."
6. **The evidence M1 built is the right kind and is kept as the test of record:** an AST scan banning those names,
   exactly one `pq` call (`read_table`), and a completing run with `ParquetFile`, `read_metadata`, `read_schema` and
   `ParquetDataset` all monkeypatched to raise. **A prohibition is specified against what the code may hold, not
   against what a library does internally.**

## F3, refusal 1: a pre-read schema check conflicts with refusal 3

7. **M1's wording is ACCEPTED:** "the projection is checked against the allow-list before any IO, and the returned
   columns must equal it." The check is static, runs before any IO and again inside the reader, and the post-read
   equality check is what makes it binding rather than advisory.
8. **One addition, required.** A variable absent from a file surfaces only as pyarrow's missing-field
   `ArrowInvalid`, which M1 catches and discards. **A blanket catch would silently convert a real read error into
   "variable absent"** — a zero manufactured from a failure. The catch is **narrowed to the missing-field case**, by
   matching that condition explicitly, and **every other `ArrowInvalid` propagates**. A test plants a different
   `ArrowInvalid` and asserts it is not swallowed.
9. **M1's handling of the message is correct and is recorded:** the error text lists the file's column names and
   types, which is schema text and carries no values, and the guard never logs or re-raises it.

## F4, §2: the definition of G, which decides DO's confirmatory status

Three readings were available: at least 1 scorable +72 h row; at least 30, the stamped statistic's site rule; or
round-3's planning rule (≥ 395 observed hourly-days and an issue window > 0.25 yr).

10. **G is fixed as: HUC4 units with at least 30 scorable +72 h rows.** M1's reasoning is adopted — those are the
    sites the gate statistic actually scores, so any other reading would define the unit by one rule and score it by
    another.
11. **This is fixed before any count has been seen**, which the record states explicitly. The counts script's own
    refusal to run unless the authorisation record names `g_definition` is **kept and required**, so the binding
    cannot be supplied after the fact.
12. **The other two readings may be computed and registered, and are marked descriptive.** Hiding them would be
    worse: the row names the bound definition, and the other two carry "descriptive, not the bound definition of G"
    so that no later reader can treat them as live alternatives.

## The two smaller points

13. **No change needed, and both are accepted as reasoned.** `_n > 0` ⇔ a finite hourly mean follows from the hourly
    builder dropping out-of-range readings before aggregating, with a parity test against the stamped
    `hourly_series` + `ref_window_hourly_clim` path; and the log transform adds no value-dependent mask, being
    `log(max(x, 0) + offset)`.
14. **The local-standard-time point is carried forward, not closed here.** `hx_data` falls back to −6 h for sites
    missing from its sites table, which is every new site, so the look's own offset table must match the list's `tz`
    field. **That belongs with the M1-H3 look route, pinned, reviewed and stamped before G-1**, as M1 placed it.

## Order

15. Revision 4 carries the lead's six edits **and** the F1–F4 wording above. The re-check covers both sets. Then
    M1 chmods the amendment to 0444, reports the sha, and the lead stamps. The guard stays in scratch, unrun against
    the real tier, until its own review, pin and stamp.
