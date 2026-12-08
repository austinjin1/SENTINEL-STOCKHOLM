# M2 SENTINEL-Orbit, round 3: lead rulings 04, pre-look scope of the v1 looks (2026-12-08)

**Context.** The per-seed re-review (`docs/preregistration/reviews/orbit_v1_perseed_rereview_20261208.md`) found two blocking items (C-1, C-2) and two required decisions (C-3, C-4) for candidate `3a7eab0b…`.
- Its own per-seed change is correct.
- No look has been claimed, and these rulings are made before any claim.
- They narrow what the looks can claim. None widens a claim, and none changes a statistic, threshold, comparator or the frozen candidate.

## Rulings

**O16 (C-1). Events E4a are DESCRIPTIVE at these looks.**
- An event SOTA label needs §15.1(iii) and R-5 for each frozen network. The frozen look seals event probabilities for the ensemble only, and no per-network calibrated event probability was ever frozen.
- Building one now, just before a single-use look, would be a new procedure.
- So the event results are reported from the ensemble, descriptively, and they carry no SOTA label.

**O17 (C-2). The secondary test cells are not evaluated at these looks.**
- These are the non-lake test rows and train role × test years.
- They were descriptive only (protocol §2.2 "Secondary (test)"; arch-v2 amendment §1.1). §9b's look list omits them.
- They are recorded as descoped before the claim. No label route is lost.

**O18 (C-3). H3's within-lake skill (§7 T) and placebo (§7 B) are not evaluated at these looks.**
- The season-only reference and the shuffled-imagery placebo are not sealed, and protected rows cannot be predicted after the seal.
- H3 carries no label at these looks, and is recorded as descoped before the claim.

**O19 (C-4). The water-body bootstrap sensitivity is computed after the look by a script hashed BEFORE the claim.**
- The script is `scripts/eval/orbit_wb_sensitivity.py` (protocol §1 H1, §5; Track U §11.2).
- It reads only the sealed files, and it may carry review items N-4 to N-6.
- It is written and tested on the sealed development dry run, then hashed, with its sha256 registered before the claim.

**O20 (N-1).** In any cell where fewer than all 5 frozen networks are scored, `all_seeds_better` is false. The post-look report applies this. It cannot arise with the current sealing.

**O21 (N-2, N-3).**
- **N-2.** Tests are added so that the surviving mutations fail, including sealing the ensemble median as every network's prediction. They live outside the frozen set.
- **N-3.** The look runs only from the commit that carries the new FREEZE. The pre-flight pastes HEAD and the FREEZE sha256 from command output, and refuses any other commit.
