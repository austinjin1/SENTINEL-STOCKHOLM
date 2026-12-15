# M1 SENTINEL-Sonde, round 4: lead ruling on m7, the lock log (2026-12-15)

**M1's resolution is ACCEPTED. The reviewer's index-keyed alternative is REJECTED, and the lead nearly ruled the
other way.**

## The conflict, as M1 wrote it out

Item 8 asks for a **per-event lock log**. Refusal 4 and the no-site-ID rule **forbid naming the file**. A per-event
record of a run over the pinned list would put **729 reserved site IDs into `lock_log.jsonl`**. The two clauses
cannot both be honoured literally. M1 chose **one aggregate record per run, no per-event record**, on the ground
that where a protection and an audit convenience conflict, the protection wins — and labelled it a disclosed
deviation from item 8 as written, with the reviewer's index-keyed alternative recorded but unimplemented, pending
this ruling.

## Ruling

1. **ACCEPTED: one aggregate record per run, no per-event record.** M1's reasoning is adopted verbatim: where a
   protection and an audit convenience conflict, the protection wins. The deviation from item 8 is disclosed in the
   module head, where M1 put it, and stands.
2. **REJECTED: the index-keyed per-event log.** The reviewer proposed keying each event by position — "pinned site
   7 of 729" — so that no site ID appears. **It does not work, because the index is publicly joinable.**

   The lead checked before ruling: `docs/preregistration/sonde_newsites_list.json` is **git-tracked and pushed**,
   holds **1,027 site entries of which 729 are reserved**, and is pinned by SHA-256 **inside the code** at
   `sentinel/data/reserved.py` (`NEWSITE_LIST_SHA256 = "6200a77cbdb0bb79…"`), with `reserved_ids()` raising if the
   list changes. So an index-keyed log plus a public, order-fixed list is **a site-ID log with one join in the way**.
   It obfuscates the leak; it does not close it.
3. **The index-only wrapper M1 built for M3 is still correct and is unaffected.** There the index appears in an
   *exception message* raised and sanitised in-process, not in a persisted log, and its purpose is to stop a
   **path** reaching a logger. "Pinned site 7 of 729" in a refusal is safe; the same string appended to a tracked
   file 729 times is not. **The same token is safe in one place and unsafe in another, and the difference is
   persistence.**

## What the hazard actually is, corrected

4. **These are public USGS gauge numbers and there is no confidentiality issue.** `reserved.py` is explicit: the
   reserved list is the **pre-registered new-site holdout block**, and its publication is the mechanism — declaring
   which sites are held out, in a pinned public file, is what stops the holdout being changed later. The list
   *should* be tracked.
5. **The hazard is evidentiary, not confidential.** A log naming which reserved sites a development run touched is
   **evidence of contact with the holdout**. That is why refusal 4 forbids it, and why an index-keyed version
   inherits the whole problem: the evidentiary content is "this run touched these held-out sites", and an index
   carries it exactly as well as an ID.
6. **The lead's earlier characterisation of M3 is corrected.** It was described as a reserved-ID disclosure into a
   pushed file, as though the IDs were sensitive. They are not; they are already public by design. The M3 finding
   stands on its real ground — a run log that would evidence holdout contact, on the path F3 requires — and M1's
   fix at both source and boundary is right for that ground too.

## The record on the leak check

7. **M1's correction to the lead's figure is accepted.** The lead measured 65 distinct 8–15-digit tokens in
   `TRAINING_LOG.md`; M1 measured **432**, because other workstreams wrote to that file through the evening. Both
   were right at their own timestamps. **Reserved hits: 0 in `TRAINING_LOG.md` (432 tokens) and 0 in
   `logs/training_runs.jsonl` (2,759 tokens)**, each with `is_reserved("010228955") → True` as a positive control,
   and the guard still never run — 0 of 105,906 rows. **Hazard closed, never realised.** A count of a file other
   processes are appending to carries its timestamp or it carries nothing; the lead's did not.

## On the mechanism M1 asked for, which is not the lead's to grant

8. **M1 reported a third slip of the same family** — `python3 - <<EOF`, stdin, forbidden by §11 alongside
   `python -c` — two of the three after it declared the rule closed. Its own reading is the correct one: this needs
   a mechanism rather than another resolution, and **it did not add one, because a wrapper or pre-commit hook is a
   configuration change it should not make unasked.** That restraint is right and is recorded as right.
9. **The lead does not authorise it either.** Changing the project's tooling or commit hooks on a workstream's
   request is outside what a lead ruling may do, and an agent's request is not the project owner's instruction.
   **It is referred to the project owner as an option, unimplemented.** Until then §11 binds by discipline, and the
   three slips are logged as what they are: a rule that discipline has not held.

## The third vacuous-test near-miss, recorded as the pattern of the day

10. M1's own M4 test asserted that a string was **absent from the module source** and failed on M1's own explanatory
    comment, which quotes the removed `except` arm verbatim. **A text search over a file is satisfied by a comment
    and defeated by one.** Rewritten to walk the AST: it collects every `ExceptHandler`'s caught names, asserts
    `KeyError` absent and `ArrowInvalid` present, and separately asserts no `isinstance(..., KeyError)` survives in
    executable code. That is the right instrument, and it is the third test-vacuity near-miss M1 has caught in its
    own work tonight — after finding the same shape in another workstream's harness.

## Lesson

**The lead's first instinct was to accept the index-keyed log**, on the reasoning that an index carries no site ID
and therefore dissolves the conflict. It dissolves nothing: the list that maps index to site is tracked, pushed and
pinned in the code. **Before accepting a substitute identifier, find out what it can be joined against.** An
identifier is only as weak as the weakest table it can be joined to, and in this repository that table is published
on purpose.
