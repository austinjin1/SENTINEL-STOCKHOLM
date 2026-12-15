# Independent review — M3 SENTINEL-Microbe round-4 amendment (DRAFT)

**Reviewer:** independent reviewer, no workstream. Reports to the project lead.
**Date:** 2026-12-15
**Artefact reviewed:** `docs/preregistration/microbe_round4_amendment.md`

| | |
|---|---|
| sha256 **before** review | `c99a481a08540a039f0148db199884783fec2cf5ae139787008595e3dde5e39a` |
| verified at | 2026-12-15T17:11:35-05:00 (2026-12-15T22:11:35Z) |
| sha256 **after** review, immediately before this verdict was written | `c99a481a08540a039f0148db199884783fec2cf5ae139787008595e3dde5e39a` |
| verified at | 2026-12-15T17:26:46-05:00 (2026-12-15T22:26:46Z) |
| mode / stamp state | `0664`, mtime 2026-12-15 16:34:10 -0500, **unchanged across the review**; NOT stamped; no `microbe/prereg_snapshot` row maps it |

The artefact was not modified by this review. No workstream file was edited. This review is staged `0664` and is not stamped.

---

## VERDICT: **FAIL** (do not stamp as written)

The failure is **not** scientific. §0 and §1 are the most rigorous self-diagnosis I have reviewed in this
project: **every load-bearing number in the diagnosis reproduces from the registry, most of them exactly**,
including the finding that round 3's stamped effect size was justified from a single cherry-picked target. That
material should survive into the stamped version **verbatim**.

The file fails on four things that cannot be stamped:

1. A **blocking, live integrity breach that the file asserts does not exist**: the two round-4 scripts are inside
   the NEON look's `FROZEN_GLOBS` and **have already changed the NEON scoring-code hash** (B1).
2. A **stamped power rule silently changed** while the file twice declares nothing is changed (B2).
3. The **headline MDE column is the wrong family size**, and at the real family size round 4 clears its own new
   bar by 0.001 at ICC 0.05 (M1).
4. **DG-R4(c) is already failed by about twelve times its tolerance** on evidence that existed when the file was
   written, and is not disclosed; DG-R4(a) cannot be evaluated from any registered quantity (M2, M3).

Fixes 1–4 are mechanical. I expect a corrected file to pass.

---

## Scope and method

Every count below states its denominator. Every claim says what a call **does**, not that a name appears.

- Registry: `results/registry.jsonl`, 105,924 lines at read time, of which **5,983** carry
  `workstream == "M3-microbe"`. Row ids were matched on the `id` field, not on substring presence.
- Spent NEON look state: `/home/bcheng/STOCKHOLM/sentinel_runs/microbe/test_looks/M3_test/`.
- Round-4 code: 4 files (`sentinel/models/microbe_r4/{__init__,viae}.py`,
  `scripts/train/microbe_r4_{prep,dev}.py`).
- Round-4 development outputs: `/shared/data03/bcheng/microbe_r4/` (248 `dev/*.npz` at read time).
- Arithmetic was recomputed independently in `python3 -B -I`, 4 threads, `nice 10`. No GPU was acquired. Nothing
  was written to `/` (83 GB free, unchanged).

**England:** not read, not touched, not computed against. No path, split, experiment or file under `M3E/`,
`ea_england` or `microbe_ea_test` was opened; `ea_partition.json` was **not** read — §0's reproduction was checked
against the *stamped* `microbe_arch_v2_deviations_02.md` §0 table, which carries the same `n_eff` values, so no
England-side input was needed. `scripts/eval/microbe_ea_final.py` and `testlook_ea` functions were never called;
`testlook_ea.py` was read as source only, as the brief itself quotes it.

---

## Part 1 — Is the §0/§1 diagnosis right about round 3?

**Yes. It reproduces, and in the places that matter it reproduces exactly.** This is the most important sentence in
this review, because a round-4 design built on a mistaken diagnosis would be worse than no round 4.

### 1a. The §0 MDE table reproduces on the stamped formula (item 1) — CONFIRMED

The quoted formula is verbatim the stamped one. `microbe_arch_v2_deviations_02.md` §0 reads:

> SE(ρ) = (1 − ρ²)/√(n_eff − 3) at ρ = 0.2 … paired SE(Δρ) = SE(ρ)·√(2(1 − r))

Recomputing from the four `(ICC, n_eff)` pairs with `α₁ = 0.05/m`, `z₀.₈ = 0.8416`:

| ICC | n_eff | SE(ρ) | m=4,r=.8 | m=4,r=.5 | m=8,r=.8 | m=8,r=.5 | m=9,r=.8 | m=9,r=.5 |
|---|---|---|---|---|---|---|---|---|
| 0.02 | 598 | 0.0394 | 0.0831 | 0.1314 | **0.0890** | 0.1407 | 0.0900 | 0.1423 |
| 0.05 | 307 | 0.0551 | 0.1163 | 0.1839 | **0.1245** | 0.1969 | 0.1259 | 0.1990 |
| 0.10 | 170 | 0.0743 | 0.1569 | 0.2481 | **0.1680** | 0.2656 | 0.1698 | 0.2685 |
| 0.20 | 90 | 0.1029 | 0.2174 | 0.3437 | **0.2328** | 0.3681 | 0.2353 | 0.3720 |

Every cell of the amendment's §0 table matches to the digit it prints. The bolded `m=8, r=0.8` column is
**0.089 / 0.125 / 0.168 / 0.233 → 0.09 / 0.12 / 0.17 / 0.23**, which is the stamped dev02 table. The amendment's
claim at line 28–29 that it "reproduces the stamped table exactly" is **true**. The dev02 `r = 0.5` column
(0.14 / 0.20 / 0.27 / 0.37) is also reproduced by the `m=8, r=0.5` column (0.141 / 0.197 / 0.266 / 0.368).

### 1b. Round 3 could not detect its own committed effect (item: check the arithmetic) — CONFIRMED EXACTLY

Backing out `SE = |diff| / z(1 − p_site/2)` from the registered `extra.vs` entries of the spent look:

- **timeout route, matched comparators:** 8 target rows × 3 matched roles (`rf_genus`, `xgb_genus`, `fusion`) =
  **24 of 24** comparisons. Median diff **+0.0620**, min **−0.0058**, max **+0.3891**, **5 of 24 ≥ 0.10**.
  §1.1 prints "median +0.062 (min −0.006, max +0.389, 5 of 24 ≥ 0.10)" — exact.
- **GEO route, matched comparator:** 8 target rows × 1 `genus` comparator = **8 of 8**. Median **+0.0224**,
  **2 of 8 negative**. §1.1 prints "median +0.022 (2 of 8 negative)" — exact.
- **SE pool:** 24 + 8 = **32** comparisons; **2 are unusable** because `p_site = 0.000` makes `z` infinite
  (`log_doc` vs `rf_clr_tuned`; `log_dic` vs `genus`), leaving **30 of 32**. Median SE **0.0474**, IQR
  **0.0348–0.0715**. §1.2 prints "median SE = 0.047 (IQR 0.035–0.071)" — exact.
- **MDE80(ΔR²)** at that median SE: m=16 → **0.1801**; m=8 → **0.1697**; m=1 → **0.1329**. §1.2 prints
  **0.180 / 0.170 / 0.133** — exact to every printed digit.

So the central claim holds: **against a committed effect of 0.10, round 3's realised design could not detect its
own effect even with no multiplicity correction** (0.133 > 0.10). I confirm this independently.

### 1c. The mechanism shortfall (§1.3) — CONFIRMED EXACTLY

Best sequence-level arm minus best genus-level arm per target, superseded rows excluded, TabPFN arms excluded:

| evidence set | n targets | median ΔR² | ≥ 0.10 | ≤ 0 |
|---|---|---|---|---|
| `neon_dev/lodo_cv` | 16 of 16 | **+0.0150** | 1/16 (`ph`, +0.1086) | 6/16 |
| `neon_dev/lodo_x001_cv` | 8 of 8 | **+0.0123** | 0/8 | 2/8 |

Identical to §1.3's printed figures, and **robust to the classification boundary**: widening the
"sequence-level" class from 20 arms to 23 (adding the two `Ens[SeqSet…+Ridge[genus-CLR]]` arms and
`V4-MR-XGB[V4-3000 + genus + family + order]`) changes neither the median nor either count. Of the 45 distinct
non-superseded models on `lodo_cv`, 20 are sequence-level, 12 genus-level, 2 TabPFN, 11 tier-0/niche/other.

Scaling: to detect +0.015 at the measured median SE needs SE = 0.00395, i.e. **144.2×** the clusters =
**4,759** against the block's **33**; at m = 1, **78.5× → 79×**. §1.3's "144× … about 4,759 … 33" and "still 79×"
are exact.

### 1d. The cherry-picked effect size (§1.4) — CONFIRMED. This is the strongest finding in the file and it stands.

All three rows cited by round 3 §3.6(ii) exist, are not superseded, and **all three are `target: "log_sc"` on
`split: "neon_dev/release_002_to_001_cv"`**:

| row | model | target | R² |
|---|---|---|---|
| `da6407251f37` | `V4-XGB[harmonised-ESV-CLR]` | **log_sc** | 0.4786 |
| `90a528aaaaf8` | `Ridge[genus-CLR]` | **log_sc** | 0.3234 |
| `3e1d2b5b7768` | `XGB[genus-CLR]` | **log_sc** | 0.1419 |

The margins are +0.155 and +0.337, which is round 3's "+0.16 to +0.34". Across the **full** cross-release tables
(8 of 8 targets each, 8 models each, 0 superseded, no TabPFN rows exist on these splits at all):

| scheme | n | median ΔR² | ≥ 0.10 | ≤ 0 |
|---|---|---|---|---|
| `neon_dev/release_001_to_002_cv` | 8 | **−0.0082** | 1/8 | **5/8** |
| `neon_dev/release_002_to_001_cv` | 8 | **−0.1231** | 1/8 | **5/8** |

Exact. **A stamped committed effect was justified from the one target of eight on which the cited shift runs the
other way.** `log_sc` is the only target positive on both directions (+0.026, +0.155). I endorse §1.4's decision
to record this without reopening round 3, and I endorse recording it as a correction rather than a deviation.

The reserve-route figure also reproduces: **15 of 21** matched comparisons negative, median **−0.1491**.

### 1e. Conclusion on the diagnosis

The diagnosis is correct and the inference drawn from it — *do not re-run the round-3 claim with more n or a
cleverer estimator* — follows from it. §1.3's three-way "both failed, mechanism binds" framing is sound.

---

## Part 2 — BLOCKING findings

### B1 (BLOCKING). §2.3's isolation claim is false. The NEON scoring-code hash is **already broken**, right now.

§2.3 states:

> Code lives in **`sentinel/models/microbe_r4/`** and `scripts/train/microbe_r4_*.py` — a new namespace, outside
> every round-3 pin and outside the guard globs `sentinel/models/microbe/*.py`, so nothing in round 4 can move a
> frozen scoring hash.

The parenthetical names **one** of the NEON guard's **seven** globs. `sentinel/models/microbe/testlook.py:79`
defines:

```
FROZEN_GLOBS = ("sentinel/models/microbe/*.py", "configs/microbe/*.yaml", "configs/events/microbe.yaml",
                "scripts/train/microbe_*.py", "docs/preregistration/microbe_protocol.md",
                "docs/preregistration/events_microbe_protocol.md", "docs/preregistration/microbe_split.json")
```

`scripts/train/microbe_*.py` matches **18 of 18** files in that directory, including
`scripts/train/microbe_r4_dev.py` and `scripts/train/microbe_r4_prep.py`.

Calling the guard's own functions read-only:

- `testlook.frozen_files(REPO)` returns **70** files. **2 of those 70 are the round-4 scripts.**
- `testlook.scoring_code_sha256()` as the guard computes it is now
  `68bea25f671ada68d6a16e388c55707113138921233cb8153d3de681da3de11e`.
- The stamped value in **both** `docs/preregistration/FREEZE_microbe.json` (`scoring_code_sha256`) and
  `M3_test/TEST_LOOK.json` is `20343b04c74f4d5505e43f753cdba3a73f499aa9cbe3825393de6e11d0e7b7f0`.
- Hashing the same 70-file list **with exactly those two round-4 scripts removed** returns
  `20343b04c74f4d5505e43f753cdba3a73f499aa9cbe3825393de6e11d0e7b7f0` — **the stamped value, bit for bit**.

So the two round-4 files, and nothing else, account for the whole difference. 68 of 70 frozen files are unchanged.

**What this does, not what it looks like.** `recheck_scoring_code()` refuses on a mismatch — "nothing is scored,
no scoring row exists". The spent NEON look was *scored* at 12:03:41Z under the correct hash, so its result is not
retroactively wrong; the prep file was created 16:17 local and the dev file 16:22 local, i.e. **after** scoring.
But **any re-verification of the spent look, and any future NEON `load_freeze(check_code=True)`, now refuses.**
The lead's England-hold determination item 1 turns on "everything stays exactly as pinned and stamped"; for the
NEON scoring hash that is no longer true.

Scope of the damage, checked:

- **The 15 microbe code pins are clean**: 0 `microbe_r4` entries across 596 pinned `.py` paths (15 of 15 pins
  checked individually). §2.3's "outside every round-3 pin" is **true**.
- **England is unaffected.** `testlook_ea.FROZEN_GLOBS` (8 entries) contains no `scripts/train/` glob, and its
  closure follows `sentinel.*` imports only. Across the whole repository, **exactly 2 `.py` files mention
  `microbe_r4`** — the two round-4 scripts themselves; **nothing under `sentinel/` imports the package**, so no
  England entry point can reach it. Pin `028af755c1c1` and scoring hash `6f2c66da…` are untouched.
- `sentinel/models/microbe/` itself is unchanged — so §7's bullet is true but **does not test the thing that
  broke**, because the breach is via the scripts glob, not the package glob.

**Required before stamping.** Move the round-4 scripts outside `scripts/train/microbe_*.py` — e.g.
`scripts/train/microbe_r4/{prep,dev}.py` (pathlib's single `*` does not cross `/`, so a subdirectory escapes the
glob) or a non-matching stem such as `scripts/train/m3r4_{prep,dev}.py` — then re-verify that
`testlook.scoring_code_sha256()` equals `20343b04…` and say so in the file. §2.3 must enumerate **all seven**
NEON globs and the England globs, not one. §7's bullet should be restated as "`testlook.scoring_code_sha256()`
equals the freeze's `20343b04…`", which is checkable; the present wording is not.

### B2 (BLOCKING). A stamped power rule is changed while the file twice says nothing is changed.

§3.1 bullet 4:

> A determinand whose realised MDE(Δρ) at the bounded ICC and **r = 0.5** exceeds 0.20 is **descriptive outright**
> (dev02 §0, kept as stamped).

dev02 §0 says the opposite about `r`:

> For each added determinand the ids freeze (§5.3) records the label-free MDE(Δρ) at the bounded ICC and
> **r = 0.8**. A determinand whose MDE(Δρ) exceeds **0.20** is **descriptive for every Δρ comparison**…

Substituting r = 0.5 for r = 0.8 is a **change to a stamped power rule**, and it is material: at m = 8 the
descriptive-outright trigger moves from firing only at ICC 0.20 (0.233 > 0.20) to firing at ICC 0.10 as well
(0.266 > 0.20). The change is **conservative** — it makes claims harder, so it cannot manufacture a label, and I
have no scientific objection to it. The objection is that it is presented as "kept as stamped", and §6 bullet 2
states the file "does **not** change any round-3 rule, committed effect, estimand, α, **power rule**, family,
split or scorer." Two statements in the same file are inconsistent with the file's own §3.1.

**Required:** either keep r = 0.8 in that rule and quote r = 0.5 only as a disclosed sensitivity, or declare the
substitution explicitly as a round-4 deviation and strike "kept as stamped" and the §6 claim. A reviewer or a
future reader must not have to diff the file against dev02 to find a changed power rule.

---

## Part 3 — MAJOR findings

### M1. The headline MDE column is the wrong family size, and the new bar clears itself by 0.001.

§0 item 2 concludes:

> **The honest column for round 4 is r = 0.5**, which is the bold column above: **0.13 at ICC 0.02, rising to 0.34
> at ICC 0.20.**

**The √(2(1 − r)) claim itself is correct** and I confirm it: for two paired estimates of equal variance σ² with
correlation r, `Var(ρ₁ − ρ₂) = 2σ²(1 − r)`, so a *less* correlated pair has a *larger* paired SE and a *worse*
MDE. §0 item 2's reasoning — that a structurally different architecture worsens the paired MDE and that round 4
has not earned r = 0.8 — is sound, unusual, and to the workstream's credit. (It inherits dev02's approximation of
using prediction rank-correlation as a proxy for the correlation of the two ρ *estimates*; that is the stamped
approximation and I do not reopen it.)

But **0.13 … 0.34 is the `m = 4` column, not the `m = 8` or `m = 9` column.** §0 item 1 has just argued that
family size is *not* a lever and that this file "does not pretend it is" — then the headline quotes the smallest
of the three family sizes it discusses. At the family sizes the England design actually carries:

| | ICC 0.02 | ICC 0.05 | ICC 0.10 | ICC 0.20 |
|---|---|---|---|---|
| m=4, r=0.5 (quoted) | 0.131 | **0.184** | 0.248 | 0.344 |
| m=8, r=0.5 (stamped family) | 0.141 | **0.197** | 0.266 | 0.368 |
| m=9, r=0.5 (the 9 of §0 item 1) | 0.142 | **0.199** | 0.269 | 0.372 |

**Consequence the lead must see.** §0 item 3 asserts "0.20 is attainable at ICC ≤ 0.05 and not above it". At
m = 4 the margin at ICC 0.05 is 0.016. At m = 8 it is **0.003**. At m = 9 it is **0.001**. That is not a design
margin; it is a rounding artefact. Round 4 has honourably raised its own bar, but at the realistic family size the
new bar is attainable only in the ICC ≤ 0.02 band with any real margin, and the ICC is **unknown** — dev02 §5.3
bounds it label-free only at the ids freeze, which has not happened.

This is the item the brief flagged: *a round whose MDE exceeds its committed effect is a round that cannot
succeed.* Round 4 does not fall into that trap outright, because above ICC 0.05 the dev02 descriptive-outright
rule converts the determinand to descriptive rather than letting it fail. But the file should say plainly that at
ICC ≥ 0.10 **no** determinand can carry a comparative claim at Δρ = 0.20, so the England look's entire claim value
is contingent on a label-free ICC bound of roughly 0.05 or below.

**Required:** quote the `m = 8` (or `m = 9`) r = 0.5 column as the round-4 bar, state the 0.001–0.003 margin at
ICC 0.05 explicitly, and state the ICC band in which a claim is possible at all.

### M2. DG-R4(c) is already failed by about 12× its tolerance, on evidence that existed, and is not disclosed.

§3.2 is titled "First-pass development result, disclosed before review" and discloses **one** scheme. I verified
its numbers independently from the 248 `dev/*.npz` files, re-deriving out-of-fold R² against
`design.load_design(with_release_v1=True)` (`includes_holdout == False`, 1,732 rows) and
`microbe_geo.load_dev_targets` (16 targets loaded, so the primary-only fallback branch is not firing):

**`release_001_to_002`, `viae`, seed 0, 19 of 19 folds — reproduces exactly:**

| target | viae | best registered non-TabPFN comparator | margin | amendment prints |
|---|---|---|---|---|
| log_sc | −0.008 | 0.539 `V4-Ridge[harmonised-ESV-CLR]` | **−0.547** | −0.547 |
| do | −0.152 | 0.197 `RF[DOY+location]` | **−0.350** | −0.350 |
| log_no3 | −0.193 | 0.121 `Ridge[DOY+location]` | **−0.314** | −0.314 |
| log_tn | −0.110 | 0.152 `V4-Ridge[harmonised-ESV-CLR]` | **−0.262** | −0.262 |
| log_doc | −0.037 | 0.196 `Ridge[DOY+location]` | **−0.234** | −0.234 |
| log_turb | −0.521 | −0.351 `V4-XGB[harmonised-ESV-CLR]` | **−0.170** | −0.170 |
| log_chla | −0.101 | 0.033 `Ridge[genus-CLR]` | **−0.135** | −0.135 |
| log_tp | −0.251 | −0.253 `Ridge[genus-CLR]` | **+0.002** | +0.002 |

**8 of 8 figures match. Behind on 7 of the 8 targets that have a comparator, by 0.135–0.547.** §3.2 is accurate
and it is to M3's credit that it was written before the lead asked.

**But §3.2 omits two things it already knew.** At the time the file was written (16:34 local) the `lodo` scheme
was complete for `viae` at seeds 0 and 1 (19/19 each) and nearly so at seed 2 (18/19). On that evidence:

| | viae mean pooled R² over the 16 determinands | best non-TabPFN comparator with all 16 | gap | DG-R4(c) tolerance |
|---|---|---|---|---|
| seed 0 | **0.0900** | 0.3472 `V4-MR-XGB[V4-3000 + genus + family + order]` | **−0.257** | 0.02 |
| seed 1 | **0.1392** | 0.3472 | **−0.208** | 0.02 |
| seed 2 | **0.0952** | 0.3472 | **−0.252** | 0.02 |

27 of the 43 non-TabPFN `lodo_cv` models have all 16 determinands; the top six range 0.3295–0.3472, so the
conclusion does not depend on which is called "best": **DG-R4(c) "No in-release regression" is currently failed by
10–13× its own tolerance, in every seed.** The condition exists precisely to catch "a model that only transfers
because it learned nothing" — and that is what the numbers currently say VIA-E is. A file that discloses the
cross-release miss but not the larger in-release miss is honest in what it says and materially incomplete in what
it omits.

Second omission (timing, not fault): `release_002_to_001` `viae` seed 0 is now also complete at 19/19 and is
**behind on 8 of 8** comparable targets (−0.023 to −0.319). §3.2's "the other direction … [is] still fitting" was
true at 16:34 and is no longer true; the picture the lead will stamp against is worse than the one disclosed.

DG-R4(d) status on the same evidence: `viae` seed 0 has cross-release R² > 0 on **3 of 16** determinands
(001→002) and **5 of 16** (002→001).

**Required:** §3.2 must report the `lodo` mean against DG-R4(c) and the second cross-release direction, with the
same candour it already applies to the first.

### M3. DG-R4(a) is not operationalised and cannot be evaluated from any registered quantity.

Three defects, any one of which blocks a gate decision:

1. **"The best published comparator of §4" is ambiguous.** §4 has six bullets. Two are published methods
   (`WA-PLS[V4]`, ter Braak & Juggins 1993; the Warren et al. 2026 recipe). Four are not published — matched table
   arms, same-information controls, tier-0, the X8 ensemble — and §4 labels them correctly as such. But §3.1 sets
   the claim bar "against **every** comparator of §4 (intersection–union)" while §3.1's gate (a) says "the best
   **published** comparator". If (a) means only the two published bullets, the gate is strictly weaker than the
   claim bar it is supposed to predict; if it means all of §4, the word "published" is wrong. **A gate and a bar
   that differ in population do not compose.**
2. **The quantity does not exist.** There is **no round-4 comparator script** anywhere in the repository, and no
   registered round-4 comparator row. Worse, as §3.2 itself states and I confirm: on
   `neon_dev/release_001_to_002_cv` and `neon_dev/release_002_to_001_cv` there are **64 r² rows each = 8 models ×
   8 targets**, and all 8 targets are primary. **0 of the 8 GEO determinands has a registered comparator on either
   direction.** For half the family, DG-R4(a) is undefined today.
3. **The threshold is borrowed across metrics.** §0 item 3 sets the committed effect at **Δρ ≥ 0.20** (Spearman,
   England, clustered by letter group). DG-R4(a) demands **≥ 0.20 ΔR²** (development, NEON, out-of-fold, grouped
   by domain). Nothing in the file connects the two, and nothing need: a +0.20 ΔR² on NEON development implies
   nothing about Δρ ≥ 0.20 on England. The numerical coincidence reads as a derivation and is not one.

**Required:** name the comparator set for (a) exactly (model names, not a bullet reference), register the GEO
comparators on both directions before the gate is evaluated, and either justify the ΔR²→Δρ transfer or state
plainly that 0.20 was chosen for the gate independently.

### M4. `viae_seqoff` does not isolate the mechanism under test.

§2.2 calls `viae_seqoff` "**the decisive ablation**" and describes it as:

> φ is replaced by a learned per-window vector; a window unseen in the fit rows contributes 0. This is round 3's
> information regime inside round 4's architecture.

Reading `scripts/train/microbe_r4_dev.py:159-173` and `pack()` at 101-132, what the arm actually **does** is two
things at once, and the second is not the thing under test:

1. It removes sequence information (intended).
2. It **adds `128,724 × 64 ≈ 8.24 million` free trainable parameters** (`nn.Embedding(phi_all.shape[0], 64)`,
   added to the AdamW parameter list at line 173) to a model fitted on roughly 1,300 samples. `viae` has **no**
   per-window parameter at all. So `viae − viae_seqoff` confounds "sequence information" with "a ~70× increase in
   parameter count". A win for `viae` is as consistent with `viae_seqoff` overfitting as with vocabulary
   invariance. Round 3's regime was ESV-CLR *columns into a regularised GBM or ridge*, not a free embedding table;
   calling this "round 3's information regime" overstates the match.

Second, **"a window unseen in the fit rows contributes 0" is false as implemented.** The *embedding row* is zeroed
(line 169), and it stays zero — unused rows take no gradient and AdamW's decoupled decay multiplies zero by a
scalar — but `SetEncoder.forward` then computes `h = self.phi(φ)`, and `self.phi(0)` is **not** zero: it is
`GELU(W₂·GELU(b₁) + b₂)`, a nonzero constant set by the two `nn.Linear` bias terms. That constant enters the
weighted mean, the weighted standard deviation and the attention softmax, **and the unseen window's abundance
still enters `wsum`**, which is not renormalised. So an unseen window does not vanish: it injects a constant
vector and dilutes every other window's weight. Round 3's tables genuinely drop an unseen column and renormalise.
`viae_seqoff` is therefore *handicapped relative to round 3*, in the direction that inflates `viae − viae_seqoff`
— i.e. in the direction of the claim.

Current evidence that this is not hypothetical: `viae − viae_seqoff` at seed 0 is median **−0.0396** on
001→002 (10 of 16 ≤ 0) but **+0.1843** on 002→001 (12 of 16 ≥ 0.10). A mechanism claim whose sign flips with the
direction of the same shift is not yet a mechanism claim.

**Required:** add an **equal-capacity, sequence-free** control — the cleanest is φ replaced by a *frozen random*
64-d vector per window, so parameter count and the pooling arithmetic are unchanged and only the information
differs — and correct §2.2's description of what an unseen window contributes, or renormalise so that it is true.
Without one of these, a `viae` win over `viae_seqoff` cannot be attributed to vocabulary invariance, which is the
exact misattribution the ablation exists to prevent.

### M5. The GPU budget is already falsified by the workstream's own in-flight timings.

§5 declares `684 folds | 5–50 s measured (median ≈ 15 s) | ≈ 3.5 GPU-h`, total **≤ 5.0 GPU-h**.

From the `info.fit_s` field of the **253** units on disk (248 `dev/` + 5 `dev_smoke/`):

| | declared | measured |
|---|---|---|
| min | 5 s | **3.4 s** |
| median | ≈ 15 s | **30.3 s** |
| max | 50 s | **171.8 s** |
| mean | — | **38.2 s** |
| consumed so far | — | **2.68 GPU-h for 253 units** |

Linear extrapolation to the declared 684 units (4 arms × 3 schemes × 3 seeds × 19 folds = 684, which checks out)
gives **≈ 7.3 GPU-h at the mean** and ≈ 5.8 GPU-h even at the median — i.e. the **≤ 5.0 GPU-h total is exceeded
before the headroom line is touched**, and the 3.5 GPU-h line item is roughly half of what the measurement says.

**Required:** re-measure and restate, or reduce the arm × seed grid. A budget contradicted by the run already in
flight should not be stamped.

---

## Part 4 — MODERATE findings

### Mo1. §1.1's `fusion` margin range does not reproduce.

§1.1 says of the binding `fusion` comparator: "its margins are **+0.016 to +0.085** with one p_site below 0.05
(log_doc, 0.006) out of eight."

The 8 of 8 registered `fusion` comparisons on `M3/test/timeout` are:

| target | diff | p_site |
|---|---|---|
| log_chla | **+0.3891** | 0.211 |
| log_doc | +0.0854 | **0.006** |
| log_tp | +0.0398 | 0.574 |
| log_no3 | +0.0327 | 0.304 |
| log_tn | +0.0287 | 0.528 |
| do | +0.0221 | 0.616 |
| log_sc | +0.0163 | 0.708 |
| log_turb | **−0.0058** | 0.838 |

The stated range is the **middle 6 of 8** — it drops the maximum (+0.389, 4.6× the stated ceiling) and the one
negative. The "one p_site below 0.05 (log_doc, 0.006)" part is exact. Note the direction: the misstatement makes
the novelty look *smaller*, i.e. it strengthens the file's own diagnosis. It is still a number that does not
reproduce, in a sentence the file calls "the claim, stripped of everything else".

### Mo2. §1.1's tier-0 sentence overstates the result against the trivial references.

§1.1: "The candidate was **not** beaten by the trivial references. Against tier-0 the margins on the timeout route
are +0.12 to +0.81 ΔR² with p_site = 0.000–0.03 on five of eight targets."

The 8 of 8 tier-0 comparisons: `log_sc` +0.806 (p 0.000), `log_chla` +0.562 (0.153), `log_turb` +0.316 (0.030),
`log_tp` +0.304 (0.119), `log_doc` +0.238 (0.004), `log_tn` +0.200 (0.129), `log_no3` +0.124 (0.229),
**`do` −0.091 (0.552)**.

- `p_site ≤ 0.03` on **3 of 8**, not five.
- The margin lies in [+0.12, +0.81] on **7 of 8** — `do` is **negative**, so the candidate *is* beaten by tier-0
  `context_ridge` on one of eight targets (not significantly, p 0.552). "not beaten by the trivial references"
  should be "not significantly beaten".

### Mo3. §1.4's absolute-collapse table mixes two different best-of-N populations.

The `lodo R²` column is best-of-**all** V4/ESV arms on `neon_dev/lodo_cv` (e.g. log_sc 0.814 = `xgb_v4clr_3000`,
log_doc 0.398 = `xgb_v4clr_context`), while the `002→001` and `001→002` columns can only be best-of-**2**, because
only `V4-Ridge[harmonised-ESV-CLR]` and `V4-XGB[harmonised-ESV-CLR]` were ever fitted on those splits (8 models ×
8 targets = 64 rows per split, of which 2 models are sequence-level). Like-for-like over the same two arms:

| target | printed drop | like-for-like drop |
|---|---|---|
| log_tp | 1.673 | 1.665 |
| log_doc | 0.645 | 0.601 |
| log_turb | 0.609 | 0.586 |
| do | 0.533 | 0.509 |
| log_no3 | 0.408 | 0.355 |
| log_tn | 0.372 | 0.322 |
| log_sc | 0.336 | 0.297 |
| log_chla | 0.196 | 0.191 |

The inflation is 0.005–0.053 and the headline "0.20 to 1.67 ΔR² of head-room" survives as 0.19 to 1.67, so the
conclusion is unaffected. But §1.3 flags its own best-of-N bias where the bias runs *against* the novelty and does
not flag it here, where it runs *for* the argument. State the comparison population in the table caption.

### Mo4. §5's kill rule on the information claim is not operationalised and is currently inert.

> or `viae` − `viae_seqoff` ≤ 0 on both cross-release directions in every seed, which falsifies the information
> claim outright.

No aggregate is named. Over 16 determinands × 2 directions × 3 seeds there are 96 such differences; read
literally, all 96 must be ≤ 0, which will essentially never occur, so the rule can never fire. Read as "the median
over determinands", it is currently −0.0396 on one direction and +0.1843 on the other, so it also does not fire —
but the sign flip is itself the finding, and no condition in the file captures it. **A kill rule that cannot fire
is not a kill rule.** Name the statistic (median over the qualifying determinands, per direction, per seed) and
add a condition on direction-consistency.

### Mo5. The TabPFN closure is correct in substance but its counts are wrong. Enumerated by tool, not by eye.

- **`FREEZE_microbe.json` — the amendment says it "contains no TabPFN entry".** The string `tabpfn` occurs on
  **8 of 1,0xx lines**; by node, **2 of 718 leaf values** and **6 keys**. What each one *does*:
  - `scoring_code_files[46]` = `sentinel/models/chemtox/tabpfn_model.py` — a path in the frozen **file list**,
    reached through another workstream's import closure. Not a microbe comparator. (Side note: it means the
    microbe NEON scoring hash depends on a chemtox file — a separate fragility worth a look, unrelated to round 4.)
  - `governing_sha256[…LEAD_RULING_NO_TABPFN_20261208_rev1.md]` and `[…_20261208.md]` — sha256 of the two
    rulings that **exclude** TabPFN.
  - `stamp_rows.no_tabpfn_ruling_rev1` = `646092e919b2`, `stamp_rows.no_tabpfn_ruling` = `e84863dd805e`,
    `stamp_rows["round3_deviations_05 (no TabPFN)"]` = `59f169e2047d`,
    `stamp_rows["round3_deviations_06 (non-TabPFN baselines; D6-1..D6-4)"]` = `591811d53920` — the exclusion's own
    stamp rows.
  - `label_text` — the sentence declaring the exclusion.
  **Verdict: 0 of 8 is a TabPFN comparator, baseline, reference role or yardstick.** `model.comparators` is 7
  names, none TabPFN; `model.pass_refs` (8 targets × 4 roles = 32 entries) contains none; `model_geo.pass_refs`
  (8 × 2 = 16) contains none; `model_geo.strongest_simple_baseline` (8 of 8) contains none. The amendment's claim
  is substantively right; it should state the denominator so the lead does not have to re-count a fifth time.
- **The live freeze does carry `xgb_v4clr_context` for both.** `model.strongest_simple_baseline.log_doc` =
  `xgb_v4clr_context` (0.3976, row `586c2a675664`) and `.log_no3` = `xgb_v4clr_context` (0.2625, row
  `03fbcb8e02a0`). Exactly as §4 states.
- **Row `7288aa7bf8bf` checks out:** experiment `microbe_round3/ssb_no_tabpfn`, metric `n_targets_changed`,
  value **2.0**, `extra.changed == ["P:log_doc", "P:log_no3"]`, script
  `scripts/eval/microbe_ssb_no_tabpfn.py`, split `neon_dev/lodo`. Matches "2 of 16 baselines changed".
- **§4 under-counts the superseded table.** `microbe_round3_amendment.md` prints TabPFN on **3** lines, not 2:
  line 314 `log_doc | P | tabpfn_v4clr (0.404)`, line 317 `log_no3 / TON | P | tabpfn_clr (0.264)`, and
  **line 319 `log_cl | G | tabpfn_clr (0.209)`**. §4 names only the two P-family ones. The live freeze is clean
  for `log_cl` too (`model_geo.strongest_simple_baseline.log_cl` = `xgb_clr_tuned`, 0.2096, row `b0cf60448878`),
  so nothing is wrong downstream — but **3 of 3**, not 2 of 3, is the count, and this is the fifth under-count.
- **Round-4 code: 0 TabPFN references in 4 of 4 files.**
- **"Round 4 reads the live freeze, never that table" is currently an assertion with no code behind it.** No
  round-4 comparator script exists, so nothing yet reads `FREEZE_microbe.json`. Add the read, or restate as an
  undertaking.

### Mo6. The restatements of hold-determination item 5 are incomplete, and one clause is in tension.

Item 5 of `microbe_round3_lead_determination_england_hold_20261215.md` requires **seven** things: (i) a new
stamped amendment **that leaves the committed effects as stamped**, (ii) a fresh binding MDE on then-current
models computed before any England read, (iii) the §5 build, (iv) the ids freeze, (v) the ICC bound, (vi) the EA
freeze, (vii) its independent review, in that order.

- §3's list has **6 of 7** in the right order; it omits (i).
- §0's parenthetical has **5 of 7**; it omits (i) and (ii), though (ii) is named in the preceding clause.
- Both say "exactly as item 5 … requires". They do not enumerate it exactly.
- **The tension:** item 5 requires an amendment that "leaves the committed effects **as stamped**". §0 item 3 sets
  **Δρ ≥ 0.20** where round 3 stamped **0.10**, and B2 above changes the descriptive-outright `r`. Both changes
  are *stricter*, so neither can manufacture a label, and §1.4 is explicit that round 3's text stands as written.
  I read this as compliant in spirit and non-compliant in letter. **The lead should rule explicitly that a
  stricter committed effect satisfies item 5**, rather than let a stamped file assert compliance it does not
  literally have.

### Mo7. No `microbe_round4/*` registry row exists, so §3.2 is unverifiable from the registry and §7's check cannot be run.

- `grep -c 'microbe_round4' results/registry.jsonl` → **0**. `viae` → **0**. `r4a_dev` → **0**. Of 5,983
  `M3-microbe` rows, **0** are round-4 rows; the 29 distinct M3 experiments contain no `microbe_round4/*`.
- §2.3 declares `Registry: experiment microbe_round4/r4a_dev, split neon_dev/<scheme>_cv`, and §7 invites the lead
  to check "No `microbe_round4/*` row existed before 2026-12-15T16:26Z, and every one since carries a `neon_dev/`
  split." The second half of that check is **vacuously true**: there are no rows at all.
- The reason, from the code: `microbe_r4_dev.py` writes a registry row only in `score()`, and only behind
  `--log-registry` (line 327); the fitting path (`run()`) writes `.npz` files and nothing else. §3.2's figures
  therefore come from unregistered `.npz` files. I reproduced them exactly (see M2), so **this is a traceability
  gap, not an accuracy problem** — but the lead cannot verify §3.2 the way §7 says to.

**Required:** run `--score --log-registry` for the completed (scheme, arm, seed) cells before the stamp, so §3.2's
numbers exist as rows, and reword §7's bullet.

---

## Part 5 — MINOR findings

- **m1.** §5: "At least **65 GB of RAM** is kept free." The project constraint is **65 GB of free disk on `/`**
  (now 83 GB, 98 % used). Misstating a hard constraint in a stamped file invites it being applied to the wrong
  resource.
- **m2.** §5's kill rule trips at "**25 CPU-h**" but the §5 budget is "**≤ 20 h**". Two numbers for one bound.
- **m3.** §5's disk figure (≈ 1.2 GB; "prep 0.1 GB measured, predictions ≈ 1 GB") is ~17× the measurement: prep is
  **61 MB** on disk and 248 prediction files are **4.1 MB**, extrapolating to ≈ 11 MB for 684. Over-estimating is
  safe; it just is not "measured".
- **m4.** §1.2's "over the **30** matched comparisons" is **30 of 32** — two comparisons are excluded because
  `p_site = 0.000` makes the SE back-out undefined. Say so; the file states denominators everywhere else.
- **m5.** §0 item 1's "0.090" is the **m = 9** value. The table prints m = 4 and m = 8 only, so the figure the
  sentence compares against is not in the table.
- **m6.** `targets_frame()` (dev script, lines 231-233) wraps the GEO target load in a bare
  `except Exception` and silently continues with the 8 primary targets. It would swallow a guard or permission
  refusal as readily as a missing-id error. It is not firing now (16 targets load), but a gate that depends on the
  GEO determinands should not have a silent 16→8 fallback.
- **m7 (verified clean).** `--prefer 7` / `--prefer 3` are preferences, not restrictions, and
  `sentinel/core/gpu.py` builds its candidate order from `ALLOWED`. The lead's hard cap
  `sentinel_runs/.gpu_locks/ALLOWED` is `0,1,3,4,5,6,7,8,9` — **GPU 2 is structurally excluded**, so §5's "never
  GPU 2" is enforced, not merely intended. But cards 4, 5, 8 and 9 are inside the cap and outside M3's stated
  allocation, so "cards 0, 1, 3, 6 and 7" is convention, not enforcement. Observed now: two round-4 processes,
  `nice 10`, on GPUs **3 and 7**, `--max-hours 1.9` (within the declared 2 h segment bound). No violation.

---

## Part 6 — Items verified clean

### Item 3 — P(England label | this file) = 0: **CONFIRMED**

Every route I could find is closed:

- **Authorisation.** §0 line 52: "**P(England label | this file alone) = 0.** This amendment authorises **no test
  look of any kind.**" §3 routes a gate pass to "a *separate* lead authorisation". §6 bullet 1: "does **not**
  authorise any test look, on any block, nor any England read, computation or file." There is no conditional,
  no "unless", and no automatic trigger anywhere in the 357 lines.
- **Code.** 4 of 4 round-4 files contain **0** occurrences of `M3E`, `ea_england` or `microbe_ea_test`, and
  **0 imports** of `testlook` or `testlook_ea` (the single string match in `microbe_r4/__init__.py:9` is the
  docstring sentence promising the opposite — prose, not an import statement).
- **Reachability.** Repository-wide, exactly **2** `.py` files mention `microbe_r4`, both of them the round-4
  scripts; **nothing under `sentinel/` imports the package**, so no England entry point's import closure can
  reach it.
- **Namespace.** The declared registry experiment is `microbe_round4/r4a_dev` with `neon_dev/<scheme>_cv` splits;
  neither matches `testlook_ea.TEST_EXPERIMENTS` `("M3E/test", "microbe_ea_test")` nor `SPLIT_PREFIXES`
  `("M3E/", "ea_england")`.
- **State.** No `M3E_test` directory exists under `sentinel_runs/microbe/test_looks/` (the only entry is
  `M3_test`), and no England freeze, ids or counts file exists.
- Subject to **Mo6** (the item-5 restatement is incomplete and one clause is in tension), **the England look is
  not reachable through this file.**

### Item 9 — test-look isolation: **CONFIRMED except B1**

- `sentinel/models/microbe_r4/` is outside **15 of 15** microbe code pins (0 `microbe_r4` entries among 596
  pinned `.py` paths) and outside the `sentinel/models/microbe/*.py` guard glob. ✔
- `scripts/train/microbe_r4_{prep,dev}.py` are outside all 15 pins ✔ **but inside the NEON guard glob
  `scripts/train/microbe_*.py` — see B1.** ✘
- No `testlook` / `testlook_ea` import in 4 of 4 files. ✔
- `M3_test/` holds exactly **three files, all `0444`**, at their original times:
  `TEST_LOOK.json` 2026-12-15 04:53:52 -0500 = **09:53:52Z** (claim), `PREDICTIONS_SAVED.json` 06:49:37 -0500 =
  **11:49:37Z** (seal), `SCORED.json` 07:03:41 -0500 = **12:03:41Z** (score) — matching the hold determination's
  three timestamps exactly. ✔
- **No `M3E_test` exists**, anywhere searched. ✔
- `microbe/test_looks` holds real spent state; I ran no full suite and report no guard refusal as a failure.

### Items 1, 6, 7, 8 — other verified points

- **§2's vocabulary-hole figure is exact.** `prep/meta.json` records `n_windows_in_r3a_vocab` 72,582 of
  `n_windows` 128,724 → **43.615 % outside**, printed as 43.6 %. ✔
- **§2.3's prep counts are exact.** 1,732 samples, 128,724 windows, 3,730,522 nonzeros; `tokens_kept` 3,765,463 +
  `tokens_dropped_no_window` 59,259 = **3,824,722**, and 59,259/3,824,722 = **1.549 %**, printed as 1.55 %. ✔
- **§2.1's cap figure is exact.** All 253 units record `mass_retained = 0.9952`; `meta.json` gives median windows
  per sample **994**, max **9,781**. ✔
- **§7's prep-integrity bullet is true.** `microbe_r4_prep.py:68-72` reads R3-A prep v2's `prep_record.json` and
  **raises `SystemExit`** if `pca.npz` or `windows150.parquet` fails its recorded sha256 — it refuses rather than
  warns. The PCA is applied as a fixed linear map (`(X − mean) @ components.T`, lines 104-109), so out-of-vocabulary
  windows are projected and **nothing is fitted in round 4**; out-of-vocabulary windows each get their own cluster
  id (lines 110-117), as §2.1 says. `meta.json`'s `r3a_prep_record_sha256` `d900cbf5…` equals the live file's
  sha256. ✔ (One gap: the record is checked against itself, not against a registry row. Row `5da4d464a01e`
  (`microbe_round3/r3a_prep`, `n_neon_windows` = 72,582) corroborates the vocabulary size, but §2.1's "checked
  against R3-A prep v2's **registered** record" is stronger than the code, which checks the local record.)
- **§2.1's early stopping is as described.** `splits.inner_validation(samples, tr_ids, frac=0.15, seed, unit="domain")`
  holds out whole training **domains**, "so early stopping mimics the outer shift". Target standardisation uses
  `np.nanmean/nanstd` over the **fit** rows only — no validation or test leakage. ✔
- **No holdout can enter.** `design.load_design(with_release_v1=True)` returns `includes_holdout == False`
  (1,732 rows), and both scripts `raise SystemExit` if it were ever True. `allow_holdout` is never passed. ✔
- **Item 6, the arms.** `viae.ARMS` defines exactly **4** configurations — `viae`, `viae_seqoff`, `viae_vdoff`,
  `viae_single` — matching §2.2's "4 counted configurations, no spare", and `--arm` is constrained to
  `choices=sorted(ARMS)`, so no fifth arm can be run. Vocabulary dropout is applied in training batches only
  (`pack(..., vd)`) and never at validation or test. ✔ **But see M4: `viae_seqoff` does not isolate the claimed
  mechanism.**
- **Item 7, the arms-to-budget arithmetic.** 4 arms × 3 schemes × 3 seeds × 19 folds = **684**, and the first
  wave is 4 × 3 × 19 = **228**, both as §5 states. Work is chunked and resumable at (scheme, arm, seed, fold) and
  skips a unit already on disk, as declared. ✔ **But see M5: the per-unit timing is ~2× the declared figure.**
- **Item 8, the GEO comparator gap.** Confirmed: **0 of 8** GEO determinands has a registered comparator on either
  cross-release split. §3.2 flags this itself and calls it "a prerequisite of any gate decision", which is the
  right characterisation. ✔

### What the file deserves credit for

Raising its own committed effect from 0.10 to 0.20; putting the MDE in §0 before any arm; recording a correction
against its own stamped justification without asking to reopen it; disclosing a first-pass result that points at
failure; pre-committing to "round 4 ends as a measurement" and to "not separable at this power"; and stating the
best-of-N bias in §1.3 against itself. None of the findings above is of the kind this project has had to chase
most often — overstated novelty, selective reporting toward a claim, or a look spent to rescue a round. The
defects are of the opposite kind: a guard glob read too narrowly, a column quoted one family size too small, and
a disclosure that stopped one scheme short.

---

## Required before the lead stamps

1. **B1** — move `scripts/train/microbe_r4_{prep,dev}.py` out of `scripts/train/microbe_*.py`; re-verify
   `testlook.scoring_code_sha256() == 20343b04c74f4d5505e43f753cdba3a73f499aa9cbe3825393de6e11d0e7b7f0`; rewrite
   §2.3 to enumerate all seven NEON globs and §7's bullet to check the hash, not the directory.
2. **B2** — declare the r = 0.8 → r = 0.5 substitution in the descriptive-outright rule as a deviation, or revert
   it; strike "kept as stamped" and reconcile §6 bullet 2.
3. **M1** — quote the `m = 8`/`m = 9`, r = 0.5 column (0.141–0.368 / 0.142–0.372) as the round-4 bar; state the
   0.001–0.003 margin at ICC 0.05 and the ICC band in which any claim is possible.
4. **M2** — disclose DG-R4(c) against the completed `lodo` seeds (mean 0.090/0.139/0.095 vs 0.347) and the second
   cross-release direction (behind on 8 of 8).
5. **M3** — name DG-R4(a)'s comparator set by model, register the 8 GEO comparators on both directions, and
   separate the ΔR² gate threshold from the Δρ committed effect.
6. **M4** — add an equal-capacity sequence-free control, and correct or implement "an unseen window contributes 0".
7. **M5** — restate the GPU budget from the measured 30.3 s median / 38.2 s mean, or cut the grid.
8. **Mo1–Mo7, m1–m6** — correct the figures and wording as listed; register the completed round-4 cells.

---

**Reviewer's note on scope.** This review verifies the artefact against the registry, the freeze, the guards and
the code on disk. It does not authorise anything, does not stamp, and does not change any file of the M3
workstream. The England look remains held and unread.

**Artefact sha256 at the close of this review: `c99a481a08540a039f0148db199884783fec2cf5ae139787008595e3dde5e39a`
(2026-12-15T17:26:46-05:00 / 22:26:46Z) — unchanged from the opening verification.**
