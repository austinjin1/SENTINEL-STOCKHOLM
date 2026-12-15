# M5 SENTINEL-Biota, round 3: lead ruling on the addendum_24 review (2026-12-15)

**Source:** `docs/preregistration/reviews/bioassess_addendum24_review_20261215.md`, PASS WITH CONDITIONS, by a
reviewer that wrote neither the entry nor the code. Written before any French test row is read.

The reviewer read the erratum (`1eab9fdf3377`) although the brief did not name it, and attacked the T-2 exemption as
the erratum directs. Its three conditions are accepted. Its judgement that condition C6 is **not** required is also
accepted, on its reasoning: C6's inputs are constants in the pinned file that the tests already assert directly,
whereas C1's input is assembled at runtime and can go wrong with no code edit.

## 1. The referred find: "novel model" in the stamped amendment (review item 5, ruling item 8)

`docs/preregistration/bioassess_round3_amendment.md` line 69 carries the table header
`| Track | C-single (novel model) | C-ens (ensemble, second candidate) |`. "novel model" is the first phrase on the
T-2 barred list. M5's sweep missed it; the reviewer found it. Referring it up rather than fixing it was correct.

**Ruling.**

1. **The stamped file is not edited.** Its bytes are pinned at `40338044b6451edcf766761ef12cc4ffad014a51f79b29ccecf2ec9b247498b8`
   in code-pin row `f0e8bffb9171`, which the lead verified matches the file on disk. Editing it would break that pin
   and every pin downstream of it.
2. **The descriptor is superseded as a description, with no file changed.** The parenthetical "(novel model)" was
   written on 2026-12-07, eighteen days before the novelty pass that produced T-2. It names a **track**, and it is
   emitted in no label, no `claim_suffix` and no candidate record. From this ruling, C-single is referred to as
   **"C-single"**, or "C-single (single model)" where a gloss is needed, in every downstream text: the candidate,
   the entries, the report and any paper section. **Nothing quotes the header's parenthetical.**
3. **The candidate records** that the stamped descriptor predates the novelty pass and is not a novelty claim,
   citing this ruling's row.
4. **The barred-phrase scan is NOT extended to stamped governing files.** Doing so would refuse them, for exactly
   the reason the erratum records: a governing file must be able to state the prohibition it imposes, and must be
   able to quote the user verbatim. The scan's scope stays `claim_suffix`, rendered label texts, label names and
   the candidate record.

## 2. The lead's own sweep of every M5-F governing and novelty file

Because M5's sweep missed a hit that the reviewer found by eye, the lead ran all twelve terms over all 96 M5-F
preregistration, review and novelty-check files, on collapsed whitespace. **27 hits, and not one is an emitted
claim.** Every hit is in one of three classes:

- **Governance stating the prohibition:** the signature-clause ruling (14 hits, since item 5 lists the barred terms
  themselves), its erratum (2), the lead novelty pass (4). This is the defect the erratum exists for.
- **The user's own words, quoted verbatim:** `bioassess_f_comparators.md` line 117 records the decision of
  2026-12-08 as *"don't use TabPFN, we should be making our own novel models"*. **This is not altered.** Rewriting
  a quotation of the user's instruction to satisfy a wording guard would be a worse fault than the hit it removes.
  That file is pinned at `d65724d07bf69cd36a6b190a1e9bba7a09773dace68f42dd2c50838b53cb80a9` in the same row.
- **The amendment's track header**, ruled on in §1, and the review itself, which quotes both.

No further referral is owed. The lead records that it first searched only the registry rows' `config` field and so
believed `bioassess_f_comparators.md` was unpinned; the pin is in `extra.files`, the reviewer's reading was right
and the lead's first reading was wrong.

## 3. The conditions

5. **Condition 2 is required.** The erratum is carried in `NOVELTY_RECORDS` and in `stamp_rows`, hash-pinned like
   the pass and the ruling, and item 5 of the ruling is read subject to it. The assertion that currently pins the
   erratum's **absence** is changed deliberately, in the same commit, not left to drift. The reviewer's reason is
   the right one: the erratum is the authority for the one permission this entry introduces, and without it a
   changed erratum would pass unnoticed where a changed ruling would not.
6. **Condition 3 is required.** C1 is closed with a **build-level** test that calls `build` rather than
   reimplementing the scan over `novelty_block()`, since reimplementing it is the same shape as the a23 key-set
   test this entry's docstring cites, and that shape is what let C1 survive. The C5 assertion is added beside it,
   so the docstring's "and in artifacts" half is enforced rather than asserted.
7. **C6 is not required**, per the reviewer.
8. **The stamped-file test is not to be read as establishing byte-identity.** It checks the clause's presence and
   the 0444 mode, and the reviewer showed it can pass against an edited file. The **pin** is the enforcement. The
   entry says so in terms, so that no later reader mistakes the test for the guarantee. The collapsed-whitespace
   comparison stays: the reviewer confirmed the clause is genuinely line-wrapped in `route.md` and appears on no
   single line, so a literal grep would miss it.
9. **"Above, not robust" keeps no prior-art sentence**, as reviewer and lead independently concluded.
10. **Order is unchanged.** The three conditions are closed, then a short re-check by the same reviewer confined to
    them, then the lead's re-pin of `bioassess_f_final.py` and stamp of addendum_24, then the freeze candidate. The
    code is not installed while a replicate lane is mid-segment.

## 4. The reviewer's correction to its own work

The reviewer's first mutation run reported 15 kills that were artefacts of its harness, which had chmod'ed the
scratch tree writable so that the 0444 assertion failed in every mutant regardless of the mutation. It noticed
because every verdict named the same test, restored 0444 and re-ran, and reported the correction unprompted.

**That is the standard.** It is also the same class of fault as incident I-2, and it is now recorded twice: **a
mutation harness must leave the mode bits of the tree it mutates exactly as it found them, or every mode-dependent
assertion becomes a false kill.** The verdicts accepted above are from the corrected run only.
