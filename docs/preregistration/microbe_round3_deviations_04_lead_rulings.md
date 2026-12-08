# M3 SENTINEL-Microbe, round 3: lead stamp and rulings on deviations file 04 (2026-12-08)

**What is stamped.** `docs/preregistration/microbe_round3_deviations_04.md`, sha256 `21cfdfc685ca35d07c41241797a0102e704231da6ba34543b07e6c8e31d25c22`. The lead read it in full.

**What existed when it was ruled.** No R3-A number of any kind and no England label. Only the label-free prep (v1, then v2, byte-identical) had run.

## Rulings

**D4-1. Deviations file 04 is accepted.** It covers:
- the disclosures N1 (transductive, label-free PCA and clusters), N2 (s-selection not re-nested; any optimism stays inside the training rows) and N3 (T = 8, shipped to the England fit);
- the readings and implementation choices of §2: F12 (VD as an independent Bernoulli rate of 0.30), F2 (the hash-based mask, exactly equal to the full draw), F1 (caches cleared from R3-A code, with the NEON modules untouched), F9, prep v2, F8 reporting and F13.

**D4-2. Gate (a) stays exactly as stamped.**
- The F8 fields (anchor-only Spearman, R3-A minus the anchor, and the share of units with s = 0) are reported beside it.
- Any wording about what the residual contributes uses R3-A minus the anchor, not R3-A minus V4-XGB-nn.

**D4-3. DG-A's size: option A.**
- DG-A runs as stamped, with g_θ at up to 200 epochs.
- **Checkpoint.** After the first DG-A job (about 2–4 units), M3 re-projects DG-A from the budget ledger. If the projection of the R3-A line passes 30 six-thread job-hours, DG-A stops and M3 reports to the lead before continuing.
- Option B, a 100-epoch cap, is not adopted now.

**D4-4. Scheduling.**
- DG-A is the gate of the round's first-of-its-kind route, so it gets ONE CPU slot beyond M3's current three. The slot runs at nice 10 with 4 threads, while the 5-minute host load stays below 60, and it pauses if the load passes 80.
- DG-A starts only after both of these exist:
  - this stamp;
  - a PASS of the independent re-check of the R3-A pin `1d912b75f92b`, which the driver verifies (review F3).
- Part (b) waits for the NEON pre-fit's anchor states for all 19 domains.

**D4-5. NEON fixes, subject to the NEON reviewer's re-check of pin `cdd7cd0b6970`.**
- **B-3 is accepted.** `prefit_extra.py` is tied to the extra units and to the FREEZE's row only. The 117 main units never import it.
- **B-4 is accepted as proposed:** a per-value bound of 1e-5 plus 128 float32 units in the last place of the reference. The closure's rehearsal reports its figures across all 19 domains, and the reviewer confirms them.
