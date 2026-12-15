# M3 SENTINEL-Microbe: lead determination on the NEON freeze incident (2026-12-15)

**A spent test look was temporarily unverifiable. It has been restored, and the restoration is measured.** This
record exists because the fact that it happened must survive the fact that it was fixed.

## 1. What happened

M3 created two round-4 development scripts at `scripts/train/microbe_r4_dev.py` and
`scripts/train/microbe_r4_prep.py`. `sentinel/models/microbe/testlook.py` defines **seven** `FROZEN_GLOBS`, one of
which is `scripts/train/microbe_*.py`. Both new files matched it, so both were absorbed into the frozen scoring-code
set of the **NEON test look** — a look claimed 2026-12-15, scored once, closed with no label, and unrepeatable.

**Consequence:** `scoring_code_sha256()` returned `68bea25f671ada68d6a16e388c55707113138921233cb8153d3de681da3de11e`
against the stamped `20343b04c74f4d5505e43f753cdba3a73f499aa9cbe3825393de6e11d0e7b7f0`. **Re-verification of the
spent look refused.** No result changed and no score moved; what was lost was the look's ability to prove it was
scored by the code it says it was.

1. **Found by the independent reviewer of the round-4 amendment**, not by the workstream and not by the lead. §2.3 of
   the amendment asserted the new files were outside every pin and guard glob, and the reviewer checked the
   assertion against `FROZEN_GLOBS` instead of against the amendment's prose.
2. **The lead verified it before acting**, from the files: the glob list, the two matches, the frozen-set membership
   and the hash mismatch.

## 2. Restoration, measured by the lead independently of the workstream's report

M3 stopped all five round-4 fits first, releasing GPUs 0, 1, 3, 6 and 7, and preserved **274 fold files** on
`/shared/data03/bcheng/microbe_r4/dev/`, so no development work was destroyed. It then moved both files to
`scripts/train/round4/r4a_dev.py` and `scripts/train/round4/r4a_prep.py` — renamed **and** relocated, so they fail
the non-recursive glob twice over — and adjusted `REPO = parents[2]` to `parents[3]`.

**The lead's own measurement, after the move:**

| | |
|---|---|
| `scoring_code_sha256()` | **`20343b04c74f4d5505e43f753cdba3a73f499aa9cbe3825393de6e11d0e7b7f0`** |
| stamped in `TEST_LOOK.json` | `20343b04…` — **MATCHES** |
| glob-matched frozen files | **43**, with **zero** round-4 files among them |
| old paths | absent |
| GPUs 0, 1, 3, 6, 7 | released (only M4's cards 4 and 5 remain busy) |

3. **The look is verifiable again, bit for bit.** M3 additionally confirmed the hash equals both `TEST_LOOK.json`
   and `FREEZE_microbe.json`, that `frozen_files()` equals the stamped `scoring_code_files` **as a set and not only
   in count**, and that `FREEZE_microbe.json` still hashes to `TEST_LOOK.json`'s `freeze_sha256`. **England is
   untouched** at `6f2c66da393fbad8…` with its prefixes unchanged.

## 3. The 70-versus-45 discrepancy is resolved and is NOT a second finding

The lead required this be established rather than rounded away, having measured 45 where the reviewer said 70.
**Both numbers were measurements of the contamination itself, at two different scopes**, and the frozen set never
changed size:

| figure | what it was |
|---|---|
| **68** | the stamped manifest (`FREEZE_microbe.json:scoring_code_files`) — what `frozen_files()` returns and what the hash covers. **68 stamped, 68 now.** |
| 68 = 43 + 25 | 43 glob-matched files plus 25 import-closure files (`sentinel/core/*`, `sentinel/eval/*`, `sentinel/events/*`, `microbe_{geo,wq}.py`, `microbe_final.py`, `events_microbe.py`, `chemtox/*`) that match no glob at all |
| **70** | 68 + M3's 2 — the reviewer ran `frozen_files()` on the contaminated tree and read the result as the set's size |
| **45** | 43 + M3's 2 — the lead measured only the glob subset, on the same contaminated tree |

4. **Accepted: neither figure was the frozen set, and the two are consistent with each other.** The lead's 45 was the
   glob subset described as the whole, which is the lead's own standing fault in a new place. **A trap recorded for
   the next person:** `import_closure()` also returns 43 files, which is a coincidence of size and not the same set
   — `globs == import_closure()` is **False**.

## 4. Determination

5. **No sanction and no result is withdrawn.** Nothing was scored under the contaminated hash, no claim rests on it,
   and the development work was preserved rather than discarded. The NEON look's result — no label on either unit —
   is unaffected, as is the England hold.
6. **`FROZEN_GLOBS` is a hazard for every workstream, not an M3 defect.** `scripts/train/microbe_*.py` captures any
   future file whose name begins with `microbe_`, so **any** workstream creating a plausibly named script in
   `scripts/train/` can break a closed look without touching it. Recorded as a cross-workstream finding.
7. **Required, in every workstream, before any new file is created under a path a freeze may cover:** assert
   non-membership against the **whole** glob list programmatically, and re-measure the affected
   `scoring_code_sha256()` before and after. A claim of isolation is a measurement, not a description.
8. **A test is the enforcement.** M3 adds one asserting that every round-4 file it owns matches **none of the seven
   globs individually**, with a positive control that plants a matching path and fails. It has already performed
   that check by hand for all five of its files; the test makes it hold for the sixth.

## 5. Why the amendment is not stamped, and what comes first

9. **The round-4 amendment FAILED review** (`docs/preregistration/reviews/microbe_round4_amendment_review_20261215.md`,
   sha256 `09cf0f420602d1aaa426353ec229fe4d3468cf73609d87ae7c986137aa25cd18`) and is **not stamped**. M3 correctly
   declined to re-send a sha for stamping while the document stands in its current state.
10. **The revision comes before restarting the fits**, and that ordering is a ruling, not a preference. The
    amendment's own gate DG-R4(c) is **already failed by about 12×** on evidence that existed when the file was
    written — viae's `lodo` mean 0.090/0.139/0.095 against 0.347 for the best comparator, tolerance 0.02 — and
    `release_002_to_001` is behind on 8 of 8. **`seqoff` does not isolate the mechanism**, adding ~8.24M free
    embedding parameters while its premise that an unseen window contributes zero is false. Restarting fits under a
    design whose gate has already failed, using an ablation whose contrast cannot be attributed, spends GPU-hours on
    a comparison that cannot answer anything. **The 274 preserved folds are not going anywhere.**

## Lesson

M3's own account is the right one and is adopted: it "verified against the single glob I had quoted instead of
against `FROZEN_GLOBS`" — a check written from its own prose rather than from the code. The lead did the same thing
one level up, measuring the glob subset and calling it the frozen set, and the reviewer did it too, reading a
contaminated `frozen_files()` as the set's size. **Three parties measured three different populations and each
reported theirs as the thing itself.** The only reason this closed cleanly is that the lead refused to let the
70-versus-45 difference be rounded away.
