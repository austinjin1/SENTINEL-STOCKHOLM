# Re-check: M7 Lite round-4 plan, revision 1; lock 02 / audit 02 / code pin 01

**Reviewer:** the independent reviewer of `lite_round4_plan_review_20261215.md` (AI-assisted). Written 2026-12-15.
Read-only. Only key columns were read; no `y_*`, `cens_*` or `lim_*` value of FRESH-S, VAL-PM7 or any protected
role was read. CPU only, nice 15, 4 threads. The reproduction scripts are in this session's scratchpad. No registry
row was written.

**Inputs checked**
- the plan `docs/plans/round4/M7_round4_plan.md` (rev. 1, 20:43 EST);
- ruling 01 `lite_round4_lead_ruling_01_20261215.md` (row `af45a39b4184`);
- lock 02, row `fa0e3d415404`: `lite_r4_fresh_lock_02.json`, sha256 `b7fdad85ed0f…f3b0112` (recomputed: matches);
  `keys_locked_02.parquet`; `dev_valpm7_02.parquet`;
- audit 02, row `077969367fd3`;
- code pin 01, row `2bc4f97f4205`;
- `sentinel/models/litev2/r4.py`; `scripts/data/build_lite_r4_fresh_lock.py`.

## Verdict: PASS WITH FIXES (no re-lock needed)

The ruling's fixes are in, and lock 02 reproduces exactly from an independent rebuild. One substantive error
remains, in the B4 power rule (item c). The other fixes can all be made on the dev side or in the amendment text
without re-locking FRESH-S.

---

## (a) B2: every label source is excluded — VERIFIED, with one addition

**Independent rebuild.**
- I started from my own first-review primary set (1,379 chips; it matched `deb936ea7590`).
- I built the label-source set myself:
  - national-2b sites of every labelled role (train, val, val_n and the four test roles);
  - every P2 lock site;
  - the `seen_points` of both Lite-safe teachers.
- I applied the project W8 rule (`lite/distill.py:158-174`, `flag_overlap`: same site id; ≤ 2 km; same lake by
  the Orbit rule or the HydroLAKES id). I also added a check that a source's *own* HydroLAKES id matches a FRESH-S
  id; it found 0 extra.
- Results:
  - **145 same-id / 185 ≤ 2 km / 164 same-lake / 195 sites in total, so 98 water bodies are dropped** (1,048 chips,
    525 units), exactly as in the lock.
  - Exclusion 7 then leaves 744 / 364.
  - Exclusion 8 then leaves **703 / 352**.
  - My chip-id set is **identical** to `keys_locked_02.parquet`: 0 differences either way.

**Completeness of the source list.** I enumerated every label source independently.
- **Teacher targets.** All six `teacher_targets_*` runs in `sentinel_runs/lite/` record their teacher in
  `report.json`. Each is `teacher_litesafe` or `teacher_litesafe_national`, the two teachers in
  `r4.TEACHER_SEEN` (`r4.py:48`).
- **Teacher training data.** The Lite-safe teachers are trained from scratch on matchup and GLORIA rows. Both kinds
  of row are in `seen_points` (`scripts/train/lite_teacher_litesafe.py:68-100`).
- **Stock M2 teacher.** It is not used by any Lite target file.
- **Pinned KD warm-start checkpoints** (`natstudent_…kd03_national2b…`, code pin 01) are trained on national-2b
  train rows with those targets.
- **Covered by the national-2b and P2 sources:** the anchor `anchor_model.pkl`, S1–S11, P1–P3 and S2 loc-kNN all use
  national-2b train (± `train_p2`) labels.
- **No water-quality labels:** S12 (HydroLAKES, NLCD), Clay v1.5 and the ImageNet DenseNet.

**One addition.** VAL-PM7 is now a label source: gates G3/G4, F4 selection and B4 all read its labels.
- `label_source_points` does not list it (`r4.py:175-207`; roles exclude `excluded`).
- Its disjointness is checked separately (`disjoint_VAL-PM7: true`), and I confirm it in (b).
- **Fix (minor):** add VAL-PM7 to `assert_sources_clean`, so the guard and the claim text cover it.

## (b) VAL-PM7 as a dev analogue — disjoint VERIFIED; fidelity has four gaps

**Verified**
- Every chip is an `excluded`, lake/reservoir, `n_secchi > 0` chip. All 193 water bodies are val-only: 151 hold
  `val` chips and 42 hold `val_n` chips; none holds train or test chips.
- **Disjoint from FRESH-S:** minimum site distance 2.06 km. By the W8 rule: 0 same id, 0 within 2 km, 0 same lake,
  0 shared HydroLAKES id.
- **Disjoint from training label sources** (national-2b train, P2, both teachers; W8): 0 overlaps.

**Gaps**
1. **Not every chip is pm7.**
   - 41 of 894 chips are `source2 = national1` excluded chips, and all 41 have a sample gap ≤ 1 d.
   - Gap distribution over the 894 chips: 41 (0–1 d) / 387 (2–3 d) / 257 (4–5 d) / 209 (6–7 d).
   - FRESH-S is 0 / 252 / 262 / 189.
   - `r4.valpm7_secchi_lake` (`r4.py:119-125`) does not filter on `source2`.
   - **Fix:** keep only `source2 == pm7_new`, leaving 853 chips. Declare the filter at load in the amendment; no
     re-lock is needed.
2. **Chips per unit differ** (FRESH-S units are thinner):

   | Set | Mean chips/unit | Median | Single-chip units | Effective units |
   |---|---|---|---|---|
   | VAL-PM7 | 4.63 | 3 | 51 / 193 | 82.3 |
   | FRESH-S | 2.00 | 1 | 194 / 352 | 211.5 |

   - The per-unit A2 difference is noisier when a unit has fewer chips.
   - The B4 rule (§6.1, l.216-219) scales by √(193/352) on unit counts alone, so it **under-states** FRESH-S's
     SE.
   - **Fix:** compute SE_c on VAL-PM7 resampled to FRESH-S's chips-per-unit distribution. For example, cap each
     unit at the FRESH-S per-unit count by a seeded draw and take the bootstrap mean over draws. Or use the larger
     of this and the unit-scaled SE.
3. **Its sites were used in selection.**
   - 553 of 894 VAL-PM7 chips sit at a site that also holds a `val` / `val_n` chip.
   - 130 chips share a NAIP item with a val chip.
   - Every arm and comparator was early-stopped or selected on those val chips. VAL-PM7 is therefore not unseen by
     selection: it is optimistic in level and roughly symmetric across models.
   - The gaps also mix 2–7-d label noise with same-site familiarity.
   - **Fix:** disclose this, and report G3 and B4 also on the 341-chip subset at sites without val chips
     (descriptive). G3 must not be relaxed on account of it.
4. **One shared tile with FRESH-S.** 9 FRESH-S chips share a NAIP item (DOQQ and flight date) with a VAL-PM7 chip
   whose label will now be read.
   - Ruling 01 drops FRESH-S chips sharing a tile and date with *labelled* chips. Exclusion 8 used only
     non-excluded roles and P2.
   - **Fix without re-lock:** drop the VAL-PM7 chips on those 9 items from the dev set, as a declared filter.

**Two further notes**
- 2022–23 chips: FRESH-S 201 of 703 (28.6 %; the plan's "≈ 29 %" is right); VAL-PM7 145 of 894.
- `dev_valpm7_02.parquet` is not in code pin 01's file list; `keys_locked_02.parquet` is. Add it in pin 02.

## (c) The §6.1 multiplicity / z structure — the structure is right, but z 1.645 is WRONG

**Verified as M7 states**
- **D23-17** (lead acceptance `lite_tf25_lead_acceptance_d23_17_18_20261208.md:6`, stamped in row `ec531484497c`)
  says "Holm stays at 6 tests". Deviations `lite_round3_deviations.md:468` says "the carrier's Holm family is 6
  again".
- `tf25.MDE_FACTOR = 1.65` with the comment "(z one-sided Holm-6 2.39 + z power-0.80 0.84) / 1.96"
  (`sentinel/models/litev2/tf25.py:57`).
- `scripts/eval/lite_tf25_look.py:564-572` builds two kinds of family:
  - `("carrier_fixed", arm)` over {fixed comparator × target}: 6 tests in TF25, **Holm-2** for Secchi alone;
  - `("carrier_fic", arm, b)` per comparator **across targets only**: no correction across FIC comparators. That
    is an intersection-union test, which is what M7 describes.

**Not verified: the IUT level.** The stamped reject rule is `lite/evaluate.py:172-182` (`holm_with_ci`):
`reject = Holm(α = 0.05, one-sided p) AND ci_excludes_0_better`. The CI is the two-sided 95 % percentile CI
(`tf25_stats.py:80-97`: `hi = quantile(boots, 0.975)`, `ci_excludes_0_better = hi < 0`). The stamped text says the
same: entry 23 l.232, "Holm across targets; **the CI must exclude 0**"; entry 23 l.35 / FIC 3, "a CI excluding 0";
`sota_campaign.md:21`.

So **every** comparison, IUT components included, must clear a one-sided 0.025 tail. **The effective z is 1.960
for all 21 comparators, not 1.645.** Holm-2 at 0.05 is never stricter than the CI for S5 and P3b: its first step is
α/2 = 0.025, the same as the CI, and its second step is 0.05, which is looser.

**Required correction**
- B4: MDE_c = (1.960 + 0.842)·SE_c for **every** c.
- §6.1 l.217-221 and §10 l.284-286: the IUT factor is 1.43, not 1.27. The planning MDE is about 2.91 for all 21
  comparators, not 2.58.
- §11 item 1 should be reworded to match.
- A3 stays at the stamped 1.65 (MDE 3.357). **Agreed, and correctly computed.**

## (d) C0, S12, LAGOS — VERIFIED, with two text points

**C0**
- C0 = `r3dec_cf`: §0, §4 table and §8, with no discretion. "C0 must pass G3 like every arm" (l.250-264). This
  matches ruling B1 and the C0-eligibility item.
- `r3dec_cf_mt` appears only as a G3 candidate. Its TF25 number is declared unused (l.69).
- The per-seed numbers quoted (34.751 / 34.177; edges 0.87 over the anchor, 1.34 over P3b) match
  `FREEZE_lite_tf25.json` and my first review.
- The own-anchor comparator for `r3dec_cf` is S6, the same as `lite_tf25_look.py:534`.

**S12**
- S12 is added (§6.2 l.226-230) and is in G3 (l.257) and the 21-comparator FIC set (l.189-193).
- It is not yet in code: there is no S12 file in code pin 01. That is acceptable before the stamp, but its features
  (HydroLAKES fields, NLCD buffer and release-year rule) must be frozen in the amendment before any S12 fit.
- The "morphometry alone" fallback must be decided before any S12 result, not after.

**LAGOS-US LANDSAT**
- Subset: 390 chips / 187 units in lock 02's `lagos_subset` (I re-counted: 390 / 187). The scope sentence is fixed
  (l.233-239).
- The 485-unit figure in ruling 01 referred to the pre-B2 primary. After B2, Test-N adjacency and the tile drop,
  187 is the correct number; the amendment should say so.
- Restore the draft's caveat: LAGOS's full-data model may have trained on these WQP rows, which can only favour
  LAGOS. Rev. 1 §6.3 dropped it.

**Test-N adjacency**
- Exclusion 7 works for Test-N proper: 0 FRESH-S units share a 25-km block (by chip location) with any `test_n`
  chip.
- **But 24 units / 43 chips share a block with `test_time_n` chips**, which have also never been looked at
  (minimum 2.37 km). `test_time_n` chips sit in train and val blocks by construction (`national.py:19`, rule at l.144), so
  role-of-block cannot catch them.
- **The lead should say** whether "Test-N stays pristine" covers `test_time_n`. If it does, these 24 units come out
  in a lock 03 (≈ 328 units; MDE ≈ 3.48 by the stamped rule, so A3 is still met but with almost no margin). If it
  does not, record that.
- 4-state spent test/test_time blocks are shared by chip location with 32 and 74 units. They are spent and
  descriptive, so no action is needed.

## (e) No FRESH-S label value read — VERIFIED as far as code and registry show

- **Lock and audit** read only `r4.KEY_COLS` through `pq.read_table(columns=…)` (`r4.py:85-92`).
- **Lock 02 keys file** has only key and stratum columns.
- `label_values_read: false` is set in `fa0e3d415404` and `077969367fd3`.
- **Registry.** The only `lite_r4/*` rows are the two locks, two audits and code pin 01. None is scored on FRESH-S.
- **Files.** Nothing under `sentinel_runs/lite`, `processed/naip_matchups/lite_r4_fresh` or
  `/shared/data03/bcheng/lite_r4` modified since 2026-12-14 19:00 holds FRESH-S predictions or labels. The only
  readers of the lock (`r4.load_lock`) are the guard, the audit and the code pin.
- **The FM screen** (`scripts/train/lite_r4_fm_screen.py:4, 90-92`) loads train and national_val rows only and
  calls `assert_disjoint`.
- I cannot rule out an ad-hoc read outside code and registry, but there is no evidence of one.

## Fixes, ranked

1. **(c) B4 z.** Set z_c = 1.960 for all 21 comparators, because the stamped reject requires the 95 % CI to exclude
   0. Correct §6.1, §10 and §11. Required before the amendment stamp.
2. **(b2) B4 SE.** Match chips-per-unit when transferring the VAL-PM7 SE to FRESH-S, or take the larger of the
   matched and unit-scaled SE.
3. **(b1, b4) VAL-PM7 filters**, declared in the amendment, with no re-lock:
   - `source2 == pm7_new` (drops 41 chips with a ≤ 1-d gap);
   - drop the VAL-PM7 chips on the 9 NAIP items shared with FRESH-S.
4. **(d) Lead ruling on `test_time_n` adjacency** (24 units). If it is excluded, that means a lock 03 and an MDE of
   about 3.48.
5. **(b3) Disclose** that VAL-PM7 shares sites (553 chips) and images (130 chips) with selection-used val chips.
   Report the 341-chip no-val-site subset descriptively.
6. **(a) Add VAL-PM7 to `assert_sources_clean`.** Add `dev_valpm7_02.parquet` to code pin 02. Freeze S12's feature
   list and fallback. Restore the LAGOS training-overlap caveat. State that the LAGOS subset is 187 units after
   ruling 01.
