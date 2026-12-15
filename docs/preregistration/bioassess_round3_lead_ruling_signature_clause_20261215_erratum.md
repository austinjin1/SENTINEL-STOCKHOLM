# Erratum to the lead ruling on the signature clause (stamp row `123a88bd5ed9`), 2026-12-15

**The defect is the lead's, and it was found by M5.**

Item 5 of `bioassess_round3_lead_ruling_signature_clause_20261215.md` requires a scan of twelve barred phrases over
`claim_suffix`, every rendered label text and **the whole candidate record**, failing on any hit. It also says
BioSet-MA and the hybrid "are never described as novel methods anywhere M5-F writes".

As written, that guard **refuses a correct record.** The candidate's own prohibition field has to state what it
forbids — "BioSet-MA and the hybrid are NOT claimed as novel architectures" — and a substring scan cannot tell
stating a prohibition from making the claim. Six of M5's writer tests failed on exactly this, which is how it
surfaced. The lead's own ruling text has the same property, since it contains the phrases it bars.

## Correction

1. **Exactly two fields are exempt from the scan**, `t2_no_novel_architecture` and `t2_barred_wording`. They are
   enumerated in one place, `T2_EXEMPT_FIELDS`, and nowhere else.
2. **They are pinned by EQUALITY to the constants**, not left unchecked. An exempt field that does not equal its
   constant byte-for-byte refuses.
3. **They are REMOVED from the scanned copy, not masked**, so no other content can be hidden behind them.
4. **A test asserts** that the exemption list is exactly those two fields; that the prohibition field does contain
   the phrase it forbids; that the rest of the novelty block is clean; and that a barred phrase planted in any of
   four other novelty fields still refuses.
5. **Item 5 of the ruling is read subject to this erratum.** Nothing else in the ruling changes: the label clause,
   the mandatory prior-art sentence, the barred list itself, the withdrawal condition and the strict order all
   stand as stamped.

M5's fix is adopted as M5 built it. M5 also asked the independent reviewer to attack this exemption specifically,
on the ground that it is the one place a permission was introduced. That was the right instinct and the lead
endorses it: **the reviewer is to treat the exemption as the primary attack surface of addendum_24.**

**Lesson, recorded with the earlier ones.** A guard written as a substring scan will refuse the text that declares
the guard. When a record must state its own prohibition, the prohibition is pinned by equality and excluded from
the scan by an enumerated list, never by a pattern that could grow.
