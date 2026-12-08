# M7 SENTINEL-Lite, entry 23 (project Round 3): lead stamp and rulings (2026-12-07)

**Stamped together** (the lead read every file in full on 2026-12-07):

| File | sha256 |
|---|---|
| `docs/preregistration/lite_round3_amendment.md` (entry 23) | `bcaa0796e8549db1…` (full value in the registry row) |
| `docs/preregistration/lite_tf25_lock.json` | `94e7c04cd4b631d1f69809ec1d087718613939285cf2e945e7b57f3aa601beb1` |
| `docs/novelty_checks/lite_round3_20261207.md` | `74a5f160d70dcf0c7ad6025967a1d547d91f2daf244b4bd825e69b9bfda36b85` |

**Pin check.** All 36 entries pinned in §23.12 were re-hashed by the lead, and all match.

**What governs.** These files are read with part 1, part 2 and part 3 (`bccfe345…`) of the round-3 rulings. Where
this file differs, this file wins.

## Rulings attached to the stamp

**L1. Lite is descriptive in project Round 3.** By §23.2, no TF25 cell is confirmatory. Secchi's MDE is 4.465 at
icc 1.0 against a committed effect of 3.5, and turbidity and TSS are far above theirs.
- M7 has **no label route** in project Round 3.
- The first-in-class route of the Secchi cell is recorded, but it is moot.
- Any TF25 look is descriptive, though it is still a single, hardened look (§23.8).

**L2. GPU work, descriptive.** Approved on GPU 9, total ≤ 6.9 GPU-h, under part 3 P3-1: a pre-review code-pin entry
registered first, with the review in parallel.
- `r3dec_cf` inference;
- `r3dec_cf_mt` (S8 anchor, about 1.3 GPU-h);
- WaterMAE (about 4.4 GPU-h, with its gates).

The +3 GPU-h control needs the lead's word. By P3-2, M7 never takes a GPU that a labelled workstream needs.

**L3. Before the TF25 look:**
- M2's `load_wqp_v2` has passed the lead's review (part 2, E9);
- the `litev2` review (§23.10) has passed;
- the S1–S5 and S7–S10 refits reproduce their registered national-validation MdSA within 0.01;
- a FREEZE record exists, and the lead has authorised the look.

**L4. Deletions.** Deleting the stray onnxruntime temp files in the repo root is OK, provided they are untracked and
no record pins them. List them in the deletion record.

**L5. Writable pins.** The lead sets the writable pinned files that M7 lists to 0444.
