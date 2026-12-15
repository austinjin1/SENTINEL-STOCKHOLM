# M1 SENTINEL-Sonde, round 4: lead ruling on the revision-3 review (2026-12-15)

**Source:** `docs/preregistration/reviews/sonde_round4_amendment_v3_review_20261215.md`
(`0961dd410af226ed0f6dec370149101ab2b7511d04106d1d2d492db2f86ff98f`, 0444). **PASS**, one MEDIUM, four LOW.

The window held: hashes at 09:36:34, recomputed 09:44:15 immediately before the verdict and again 09:46:06, all
agreeing, with the only file touched inside it being the reviewer's own record. The reviewer established the v2 base
**from disk** — four bioassess staging trees hold the amendment at `1211cbcc…` with its pre-edit mtime — applied the
diff and reproduced v3 byte-for-byte, and said plainly that the byte-prefix method does not apply to 13 interleaved
hunks, so exact reconstruction is the proof. That is the right instrument chosen for the right reason.

## Ruling: revision 4 is required before the stamp

The reviewer judged nothing blocking, because the general rule at §9 ("before any projection passes 460") catches the
MEDIUM. The lead agrees with the analysis and **differs on the disposition**, for one reason: a line guard that can
be satisfied while the cap is breached is a trap for whoever is watching the line guards, which is what a line guard
is for. The amendment is not yet stamped, so the fix costs a revision and not an erratum. **A stamped specification
with a known hole is worse than a one-line delay.**

1. **M-1 (MEDIUM), required.** The lead verified line 475: A7 is `30 (15–90)` with "stop-and-ask if > 45", against a
   total point estimate of 451 and a cap of 460. So A7 may reach 45 **without tripping its own line guard**, putting
   the total at **466** — above the cap with the line rule satisfied. **Tie A7's threshold to the remaining
   headroom** rather than to a fixed 45: the line stops and asks at the lower of its own figure and the headroom
   then remaining. The general §9 rule stays as the backstop; it is not the primary guard.
2. **M-2 (LOW→required), A6.** Line 474 gives A6 `24 (12–48)` and "flag at 24", so the line **flags on arrival** at
   its own point estimate. That is either a threshold meant to be higher or a flag meant to be informational, and
   as written it makes the flag carry no information. M1 states which it is and fixes it.
3. **M-3 (LOW→required), R4-C.** R4-C at about 40 GPU-h cannot fit in 9 of headroom, and the lead OK it requires is
   not tied to a cap decision. **Bind them:** the R4-C authorisation is a cap decision, and it states the then-current
   projection and headroom.
4. **M-4 (LOW→required), refusal 7.** The refusal list has **eight** numbered items, which the lead confirmed by
   count — not nine, as M1 reported. Item 7 drops the definition of an open look claim (`CLAIM.json` without
   `SCORED.json` or `ABORTED.json`). **The guard does not exist yet, so this text is the builder's instruction**, and
   an instruction that omits the definition of the state it refuses on is not a specification. Restore the
   definition verbatim.
5. **M-5 (LOW), refusal 5 — a conflict the lead resolves rather than M1.** The confirmation says "any non-reserved or
   unknown site"; the amendment says "any site not on the sha-pinned new-site list". **The amendment governs.** It is
   the coherent text and it matches the mechanism both documents describe; the confirmation's wording points the
   wrong way and is superseded for this refusal. M1 records that supersession rather than silently preferring one.
6. **M-6 (LOW), the 3-seed mean.** It is the **diagonal** `s = t`, three of the nine pairs, and it sits immediately
   after the nine-pair rule, so a reader may take it as summarising the gate. It is sound and unbiased and is kept;
   **one sentence** says it is the diagonal and is not the gate.
7. **Nothing else is reopened.** The seed counts (9 and 3), the Holm maximum as the conservative intersection–union
   reading, Stage 2 at 261 with Stage 1's corrected low of 124, the C3 quotation and its two non-licence grounds for
   Moirai, and C4's deletion all stand as reviewed.

## What the reviewer proved rather than accepted, recorded as the standard

8. **"No code changed" is proven.** v2 and v3 hold 71 pins with identical key sets and **exactly one differing
   hash — the amendment's own self-pin** — and the project's own `verify_entry()` passes, returning `7367a74a…`,
   71 pins, row `9685b79a4b4e` superseding `e7d33a558c59`.
9. **C4's zero is the reviewer's own.** It scanned all 12 remaining files with the project's own
   `reserved.is_reserved`, found 75 distinct 8–15-digit tokens and **zero** reserved hits, **with a positive control
   (`010228955` → True) proving the checker fires**. A zero from an unexercised checker is not a zero; this one was
   exercised.
10. **Outcome-informedness was confirmed, not assumed**, including the qualifier that matters: 60 `sonde_r4/diag_fold1`
    rows with negative fold-1 skill exist, written 01:55:51–01:55:55Z, **before** both the v2 pin row (02:09:06Z) and
    v3 — so they are not new information in this delta — and v3 newly requires fold-1 development scores to be
    registered, disclosed and never used as G-0 inputs.
11. **Its own correction is the lesson of the day in a new costume.** Its first pin pass reported two mismatches on
    the `dir` and `dir_npz` pins, which were artefacts of a digest convention it had invented rather than read: the
    project hashes a JSON list of (relative path, file sha256) pairs, and `dir_npz` restricts the walk to `*.npz`.
    **A reviewer who invents a digest convention measures their own convention.** Recorded beside the instrument
    faults: use the project's own function, not a reimplementation of what it probably does.
