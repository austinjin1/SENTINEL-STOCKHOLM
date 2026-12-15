# M4 SENTINEL-Toxin, round 3: lead ruling on amendment re-issue 03 (2026-12-15)

**Source:** `docs/preregistration/chemtox_round3_amendment_reissue_03.md`, sha256
`8a408c291bffd8e68cb88a8e4b348814dd821a5d35b6133c09444c68c45e9244`, 147 lines / 9,886 bytes, presented at 0664
for the lead's stamp. Code-pin entry 07 is row `01d7045a4a5c`, 55 files, registered 2026-12-08T05:06:44Z and marked
PRE-REVIEW by its own notes.

**Why this exists.** M4 was paused by the lead on 2026-12-08 — `docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208.md`
line 37 reads "**M4:** paused; not applicable" — and the pause outlasted its reason by a week. Re-issue 03 has sat
unstamped since, and with it S2(a)'s bar has had no valid basis. The workstream was restarted on 2026-12-15 at the
project owner's instruction. This ruling clears the statistical blocker; `..._no_tabpfn_binding_20261215.md` clears
the other.

## 0. Disclosure: what the lead knew when ruling

This ruling is made **after** development fits restarted, so the lead states plainly what outcome information was in
hand at the time of writing, rather than claiming a blindness it did not have:

- Live pool-validation rows from `chemtox_round3_t7x_select`, written 21:07:35Z onward, including
  `micro_rmse_exact` values of 1.7207, 1.8040 and 5.6298, and the workstream's observation that T7x fold F2 is
  returning 5.63 and 8.54 against F0/F1's 1.28–1.94.

**Why it does not bear on this decision.** Everything ruled below is a function of **unit-size counts in the frozen
T7x/T8x hold-out blocks**, whose sha256 are fixed by re-issue 02's stamp and which no fit can alter. The MDE depends
on the size vector, the committed effect, `rmse_level` and `rho` — on no fitted quantity whatsoever. A pool-validation
RMSE cannot move a count. The lead could therefore not have steered this ruling toward a result even had it wished
to, and the figures below were derived before any T7x/T8x score exists, because **no T7x/T8x row exists on any split
outside `pool_val`.** The F2 anomaly is noted for the workstream's attention and is not acted on here.

## 1. The blocks are ACCEPTED as DECLARED, not redrawn

1. **Ruling (c) is confirmed.** The frozen T7x/T8x parquets stay exactly as stamped, at
   `39a9e98be650c691…` and `d04183cc9dcca2d9…`. The begun redraw is correctly discarded and the originals restored
   byte for byte. **Redrawing a hold-out block after its composition is visible is the post-hoc move the protocol
   exists to forbid**, and the workstream was right to stop and ask rather than finish what it had started.
2. **The withdrawal of the equal-k claim is ACCEPTED.** Re-issue 02 §3 step 4 asserted that unit sizes are all equal;
   after the `~` exclusion they are not, and the claim is withdrawn rather than defended.

| | rows | units | `~` excluded | exact scored | units lost | **MDE icc 1.0** | as stamped (equal-k) |
|---|---|---|---|---|---|---|---|
| **T7x** | 1,377 | 459 | 17 | 1,360 | 0 | **0.0480** | 0.0479 |
| **T8x** | 1,320 | 440 | 19 | 1,301 | 2 | **0.0491** | 0.0489 |

## 2. A correction in the workstream's favour: the realised MDE is EXACT, not an approximation

Re-issue 03 §2 hedges: "the icc-1.0 MDE is a **close approximation** rather than exact." **That hedge is withdrawn.
It is exact.** The lead read `sentinel/models/chemtox/arch_v2_power.py` rather than the document, and then tested it:

`mde_closed_form` computes `var_sum = Σ_u n_u (1 + icc²(n_u − 1))` and returns
`z · rmse_level · √(1 − ρ²) · √(var_sum) / N`. At `icc = 1.0` this collapses to
`z · rmse_level · √(1 − ρ²) · √(Σ n_u²) / N`, which **is** the variance of an observation-weighted mean under perfect
within-unit correlation. It takes the per-unit sizes themselves, not their mean, so unequal sizes are handled
exactly by construction.

Checked numerically on synthetic size vectors (no project data read), at z = 1.959964, `rmse_level` = 1.2, ρ = 0.9:

| Size vector (U = 440) | `mde_closed_form(icc=1)` | hand `√(Σn²)/N` | match | mean-size approximation | its error |
|---|---|---|---|---|---|
| equal, k = 3 | 0.04887422 | 0.04887422 | exact | 0.04887422 | 0.000 % |
| unequal, mean 3 | 0.05381066 | 0.05381066 | exact | 0.04887422 | **−9.174 %** |
| 439 × 1 plus one × 500 | 0.54637589 | 0.54637589 | exact | 0.04887422 | **−91.055 %** |

So the equal-k assumption, had it been relied on, would have understated the MDE — **made the bar look easier to
clear than it is** — by 9 % on a realistic unequal vector and by 91 % on a skewed one. That the realised figures moved
only from 0.0479 to 0.0480 and 0.0489 to 0.0491 reflects how nearly equal these particular blocks are (0 and 2 units
lost, 17 and 19 rows of 1,377 and 1,320), **not** any safety in the assumption. The withdrawal was correct on
principle and the small size of its effect is luck.

3. **S2(a)'s ≤ 0.05 bar therefore has a valid and exact basis: 0.0480 for T7x and 0.0491 for T8x.** The realised
   figures, not the equal-k figures, are what the FREEZE records.
4. **The thin margins are accepted and named.** T7x clears by 4.0 % of the committed effect and **T8x by 1.8 %**. A
   1.8 % margin is real but it is not robust to anything. The standing condition is reaffirmed without softening:
   **any drawn row that proves unusable at the look makes that block descriptive.** T8x lost 2 units to the exclusion
   already; a handful more at the look and it does not clear.

## 3. A new finding, the lead's: `design_effect` uses icc², not icc

5. `design_effect()` and `effective_units()` compute `1 + icc²(nbar − 1)`, where the conventional cluster design
   effect is `1 + icc(nbar − 1)`. At nbar = 3, icc = 0.5 the implementation returns **1.5** where the standard
   formula gives **2.0**. For any icc strictly between 0 and 1 this is **anti-conservative**: it understates the
   variance inflation.
6. **The binding endpoint is unaffected**, because at icc = 1 and icc = 0 the two coincide (1² = 1, 0² = 0), and
   `mde_closed_form` does not call `design_effect` at all. So §2's ruling stands exactly as written.
7. **But the icc-0.5 figures (0.0340 and 0.0348) are NOT the conventional quantity and may not be presented as
   though they were.** They may be reported only with the icc² form stated beside them, and **they are not a basis
   for any bar, gate or claim.** Whether `icc²` is intended is a question for the module's own entry, not for this
   ruling; it is recorded here as a defect to resolve under its own test and review, and `mde_closed_form` is not
   edited while fits run under pin 07.

## 4. Labels rest on published comparators

8. The published-only ruling of 2026-12-09 is scoped on its face to M5 Biota, and was issued a day after M4 was
   paused, so it has never bound M4. It is **not** retro-extended to M4's comparator ladder: changing which arms run,
   now that development rows exist, would be the post-hoc change this document is about refusing.
9. **Instead, the labelling rule is tightened, which only narrows what may be claimed and so is safe to add now.**
   Any STATE OF THE ART or first-in-class label for M4 requires that **the comparators it beats be published**. The
   in-house arms stay in the ladder as internal references and may support a result; they cannot support a label.
   This is consistent with the project owner's standing instruction that comparators be published work.
10. **Three stamped comparators do not exist in code** — the S4 TRIDENT-2 retrain-from-source harness, R2-with-
    intervals (the pinned R2 fits `survival:aft` with `label_lower_bound == label_upper_bound`, i.e. point targets,
    not P1's NOEC/LOEC brackets), and the P2 ChemTox-XSL head. **No look is taken while a mandatory comparator under
    S2(b) does not exist.** Building them is stamped work needing its own addendum, test and review, and R2-with-
    intervals being mandatory *and* absent is the sharper of the two problems.

## 5. What is stamped, and what is not

11. **Re-issue 03 is stamped** with this ruling, subject to §2's correction and §3's restriction, both of which are
    recorded here rather than by editing it. Earlier stamped files are not edited, as re-issue 03 itself states.
12. **Code-pin entry 07 remains PRE-REVIEW.** Development fits run under it, as its own notes say, and nothing is
    final until the review passes. **The third independent review of addendum 07 is commissioned by the lead**, the
    first two having reviewed a moving tree — five entries drifted 3–10 files and addendum 05 drifted within four
    minutes of registration. Final selection, seeds-for-the-look, FREEZE and the look all wait on it.
13. **P(label) stays 0.20**, the committed effect stays 0.05, and §6 of re-issue 03 is unchanged in every respect.

## Lesson

The workstream wrote that its own figure was approximate when its own code computes it exactly, and the lead found
that out by reading the function instead of the sentence. **An author's account of its own weakness is evidence to
test, not a finding to adopt** — the same rule the lead applied to M5's over-harsh self-criticism on D9, now applied
in the direction that favours the author. Reading the module also surfaced the icc² defect, which the document
nowhere mentions. Both point the same way: **the code is the specification of what was computed; the prose is a
claim about it.**
