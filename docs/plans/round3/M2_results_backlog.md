# M2 SENTINEL-Orbit: RESULTS.md backlog (A9), draft for the lead to merge

**Written:** 2026-12-07 by the M2 workstream (AI-assisted), under `LEAD_RULINGS_ROUND3_20261207.md` A9 (review W1/W2).

**Rules followed:**
- Every number below is a value stored in the registry row whose id follows it, rounded as shown.
- **No new number is introduced.**
- Items with no registry row are listed as such, without numbers.
- Entries are written to be pasted into RESULTS.md's running commentary in date order. The lead edits RESULTS.md.

---

## B-1. Correction to the 2026-11-12 "M2 Orbit SSL round" entry (RESULTS.md line 173; review W2d)

> **2026-12-07 — Correction to the 2026-11-12 M2 Orbit SSL-round entry.**
> 1. **Delete** the closing sentence "the conditional branch (track-U refits, events, conformal, dry run, candidate
>    regeneration) has not been run". The branch ran; see B-2.
> 2. **"97 configurations scored on validation"** is the count of configuration hashes in `configs_tried.jsonl` over
>    all models and data versions (`cd8afa764afb`, `extra.configs_tried`).
>    - The SatWQ configurations scored on dev_v5 validation are the 14 listed in
>      `cd8afa764afb.extra.candidates_val_mdsa_chla`: 7 plain and 7 +GBM.
>    - Both definitions are stated wherever the count appears.
> 3. **"ssl3 does separate from the GBM comparators"** is qualified. It holds against:
>    - the validation-selected GBM-imagery-context: −8.125 [−16.373, −0.181], p 0.048 (`f5ba3ae6e275`);
>    - GBM-imagery: −7.202 [−13.902, −0.984], p 0.027 (`710c5ab210e7`).
>
>    It **does not** hold against the inner-selected GBM-imagery-context: −8.815 [−18.257, +0.126], p 0.056
>    (`8c2578143db1`).
> 4. **Conformal coverage at 95%** (final_v5s): add Secchi, where coverage **falls**, 0.939 (`1fa24c431d18`) →
>    0.933 (`1f798126196b`). The other targets for reference:
>    - chl-a 0.956 → 0.961 (`04138e4dd8eb`, `59e038415055`);
>    - TSS 0.916 → 0.953 (`796c04259851`, `2180b78a8528`);
>    - turbidity 0.908 → 0.940 (`0ce11f779f0e`, `fe8aa056e9d8`).
> 5. **Seed agreement against MDN_B:**
>    - ssl3 beats MDN_B in **2 of 5** seeds: per-seed differences in `903323f1393c.extra.seed_diffs`;
>      −3.957 [−8.944, +0.942], p 0.115;
>    - the incumbent `satwq_v5_noaug` beat it in 4 of 5: `4eebef69b975`; −3.925 [−9.075, +0.803].
> 6. The paired ssl3 − incumbent difference quoted by the 2026-11-24 review has **no registry row**. It is not
>    reported here. If the lead wants it in RESULTS.md, M2 registers it from a script file first.

## B-2. The conditional branch after the switch, which ran (review W1)

> **2026-11-12/13 — M2 Orbit: the downstream branch after the §6 switch to `satwq_v5_noaug_ssl3`.** Development only;
> no test row was scored.
> - **Track-U refits** of ssl3: s0–s4 completed. Their inner MdSA is in the run logs only; there is no registry row,
>   so no number is reported here.
> - **Event track** (`orbit_events_val_dev_v5`, second set, from 2026-11-13T00:39): the derived route is
>   indistinguishable from the direct head. The cost of the switch is the cost row `fb7474432753`, which carries both
>   mandatory sentences: E4a t12 ΔBrier (derived − MDN_B P) moves from −0.0117 [−0.0197, −0.0027] to −0.0094
>   [−0.0216, +0.0008].
> - **Conformal:** as B-1, item 4.
> - **Dry runs:** three row sets of `orbit_dryrun_dev_v5`, none with `supersedes`. They are now indexed by row
>   `864f3f1bc735` (see B-6):
>   - (1) 2026-11-12, incumbent, rows `91fbc92fa2ce`…`a74a7497cfc7`;
>   - (2) 2026-11-13, ssl3, pre-B-01 scorer, rows `5782b3561e79`…`3fd284422b5e`;
>   - (3) 2026-11-14, ssl3, post-fix scorer, rows `157748dc894b`…`4605b2dcdd86`.

## B-3. The dev_v5m multi-target build (review W1)

> **2026-11-12/13 — M2 Orbit dev_v5m build (keys and development values; no protected value).**
> - The first value-reading build **failed** (`f6557d5037b4`). Cause: `context._dist_m` treated many non-lake
>   coordinates as one origin.
> - The lead released one retry (`28f2882fdcb5`, gate `77c2c0a51fd5`, superseding gate `1cf72ffc94ad`). The build
>   succeeded (`d7bab2a30ee1`, builds spent 2 of 3).
> - **Track N selection cells**, fixed by count before any score (`da475214978b`):
>   - TP `valxval_lake`;
>   - TN `valxval_lake`;
>   - DOC `valxany_lake`.
>
>   The shared-scene disclosure is in the same row.
> - **aCDOM(440)** is a **declared skip** at 29 fit values against the 200 threshold (`a04da50c1a3b`).

## B-4. The comparator campaign on dev_v5m (review W1)

> **2026-11-13/14 — M2 Orbit comparator campaign: complete, NOT selected.**
> - All members owed were fitted:
>   - the stop rule (`9258dea5c7f4`) stated 1,627 members;
>   - addendum 01 corrected this to 1,528, which is recorded in `a04da50c1a3b.extra.members_owed_corrected`;
>   - compute rows run from `e307deea7b63` to `16889c430e91`.
> - `select` and `finalize` stay refused until R-19 opens, so **no comparator validation number exists**.

## B-5. The v1 freeze path: the pre-test review and its rulings (review W1/W8)

> **2026-11-13/14 — M2 Orbit v1 freeze candidate: pre-test review `fix_then_rereview`.**
> - **Blocking finding B-01** (`88ce2d5ed847`): an empty intersection returned p = 0.0. It was fixed.
> - **Lead rulings 03** (`d29f463324a7`) covered R-01..R-06. R-01 is the ruling of record for the selection switch,
>   with the citation corrected by `b7d39c91a81d` (lead) and `a64dff4815d5` (M2).
> - The binding row `3c3cbefee051` named candidate `bd0dcacc…`. It became **stale**: the candidate was regenerated at
>   03:37 with the R-07/R-08/B-02 scorer changes, which appear in no ruling (W8).
> - No FREEZE exists and no look has been claimed. §15.1 is unmet by either configuration (`cd8afa764afb`).

## B-6. Round-3 governance, 2026-12-07 (lead rulings part 2, E1/E2/E4/E9)

> **2026-12-07 — M2 Orbit: v1 candidate regenerated under E1/E2; Test-L locked; WQP loader v2 written.**
> - **E1:** a skipped cell gets no metric row. Each scoring run writes one `n_skipped_cells` row whose
>   `extra.skipped_cells` lists every skip with its reason; no skipped cell is ever written as 0.0.
> - **E2:** the look's runtime import closure is added to the frozen set: 12 files, including
>   `sentinel/data/matchups.py`, `sentinel/core/paths.py`, `sentinel/core/registry.py` and
>   `sentinel/models/sonde/guard.py`.
> - **Regenerated candidate:** bound by `429b4e1606db`, which supersedes the stale `3c3cbefee051`.
> - **Dry-run index:** `864f3f1bc735`.
> - **Test-L lock:** `a30682101bb1`.
> - **`load_wqp_v2`** (E9) is in `sentinel/data/wqp_v2.py`, awaiting the lead's review. The pinned v1 loader is
>   untouched.
> - The independent re-review of the candidate is commissioned by the lead. No look is claimed.

## B-7. The v1 looks, 2026-12-08 (both spent; FREEZE `81ccfa2a…`, commit `5441881`, go row `2c1811ffb61f`)

**Main look `M2/test`** — lead determination `21ef60c17b74` (`orbit_v1_main_look_labels_lead_determination_20261208.md`).
Its wording, verbatim:

> "On unseen lakes in 2024–2025, SENTINEL-Orbit v1 is competitive on chlorophyll-a (H1 not met). For Secchi depth,
> H2 is met against the published MDN, the GBM baseline and location kNN, with all CIs excluding 0, Holm-corrected,
> and all 5 networks better."

- The look earns **no "State of the art" label** (protocol §7a requires H1). Secchi is a confirmed secondary
  hypothesis ("H2 met for Secchi depth"); chl-a, TSS and turbidity are "competitive".
- Rows: claim `98e4cf7b2c84`, seal `96a6ba36be72`, skips `cd04b6f22ac9`; H1 chl-a vs MDN_B `c9512364aa90`, vs GBM
  `d42ae40b7bd0`, vs kNN `7a3d7de66908`; Secchi `87edaa711b3f`, `0184f632b481`, `15730048bb02`; per-seed
  `de6d296158e3` (chl-a vs MDN_B), `d555b71ab585`, `65d3ad4eb6d1`, `9bc04d5ec2a6` (Secchi). O19 water-body
  sensitivity: experiment `orbit_TEST_dev_v5_wbsens` (107 rows), which agrees.

**Track U `M2U/test`** — lead determination `19e31c7ed3a9`: the endpoint (chl-a, the same H1 comparison, refitted on
U-fit) is **not met; "competitive"**. Rows: claim `86faf7f0f89e`, seal `8b3b44ffb3d8`, skips `f08ca6282627`; vs
MDN_B `9f8fa4b5bdd7`, per-seed `720314b0c58d`; O19 sensitivity `orbit_TEST_dev_v5_trackU_wbsens` (39 rows).

Both v1 looks are spent with no "State of the art" label.

## B-8. Round-3 development arms on validation, 2026-12-08/09 (no test row read)

- **Atlas** (§2.3 kill rule, pinned O23 script `dbfc0289…`, pin `7bd4ec1a8253`): not carried — `82fe5c7982bc`
  (chl-a), `e40a85f7ce77` (Secchi), `e1f42e0a773e` (`kill_rule_passed` 0). K2 (Test-L gate) still runs under lead
  note `2b37e2479df3`.
- **A1 c1–c3** (§3.7 / R-18a, stamped `orbitv2_units.py`): kill criterion not passed — `231c3b3104c2`,
  `69b365b6d899`, `77cd2faf8442` (`a1_c2`, the lowest-chl-a configuration).
- **§3.6 selection:** v2 = **A0** — `156efb5319a9`; A0 chl-a `51f8fd0add4e`.

## Round-4 options for Orbit — DRAFT for the user and the lead (not stamped; no data read; not acted on)

Development evidence only (validation rows; no test number is used to motivate anything here):

1. **Neither novel arm beat v1 on validation chl-a**, and v1 only ties MDN_B there: v1 vs MDN_B `903323f1393c`
   (CI includes 0; per-network differences in its `extra.seed_diffs` change sign across the 5 networks); Atlas vs v1
   `82fe5c7982bc`; A1 (best configuration) vs v1 `231c3b3104c2`; A0 `51f8fd0add4e`. The v1 selection itself was
   decided by a margin far below the seed spread (selection row `cd8afa764afb`, its note).
2. **Multi-target sharing helped Secchi and not chl-a**: A1's Secchi rows (`cf67d49aa5ac`, `8d6dd7aa38f2`,
   `a23b3f86a283`) sit below A0's (`08b97ba94dcf`) while every A1 chl-a row (`d472d050751e`, `6e4d64819a13`,
   `052dac8e8b42`) sits above A0's — a sign of negative transfer onto chl-a.
3. **Cross-sensor training with an ACOLITE view hurt S2 chl-a** (Atlas `82fe5c7982bc`), while leaving Secchi level
   (`e40a85f7ce77`).

Candidate ideas, each to be pre-registered and tested on validation before any look:
- **(a) A chl-a-only head or task-conflict control** (e.g. separate chl-a fine-tuning, or gradient projection between
  targets), motivated by item 2.
- **(b) Red-edge-centred chl-a inputs for S2** (NDCI-type ratios as explicit tokens; a red-edge-weighted pixel
  attention), motivated by item 3 and the published reliance of chl-a retrieval on the red-edge band.
- **(c) A stacked v1 + MDN_B model with a matched baseline-only ensemble control (A5)**, motivated by item 1: the two
  disagree network by network, so a stack may reduce variance; the control decides whether any gain is the
  ensemble's alone.
- **(d) Seed-variance reduction is unlikely to be enough on its own:** A0 (9 networks with EMA) did not move chl-a
  relative to v1 (`51f8fd0add4e` vs `903323f1393c`'s v1 value).
- **(e) A chl-a label-quality audit on development rows** (matchup window, analytical method codes, extracted vs
  in-vivo), keys and development values only, before any new architecture.

## Not in this backlog

Test-S (`M2S/test`) and Test-L (`M2L/test`) have not been looked at.

## M2S record: notes and disclosures to carry (collected 2026-12-14; lead rulings by message)

- O27: R-14a deviation (arm validation numbers registered before the comparator validation rows).
- O31: every selected MDN_B claim member is the diagonal joint head; it was the strongest MDN_B member on validation
  for its target, so it is not a weakened comparator.
- Secchi GBM round cap; clipped NDVI; U-1 (Atlas review, reading (a)); units.py provenance (64d95f656935).
- Events omitted at M2S (O16 extends; no per-network calibrated event probabilities frozen; R-13a refits not owed).
- MDN_B interval comparison dropped (descriptive only; would need look-code quantile read-out). Conformal: v1, v2.
- E7 expanded comparator set omitted (Atlas killed; F3).
- "v1/v2 censored-row P(y ≤ DL) is reported as the share of mixture-median predictions ≤ DL, not the mixture CDF."
- Binding counts (Q1): lock keys-only per-target counts x dev_v5m validation label-survival rate per target and
  source decide R-16/R-18 status; upper bound and AquaCorr-only counts recorded beside. Censored and context
  counts: from validation rates or reported after the claim (no Test-S flag read before the claim).
- testrows rulings 1-10 (O2 via locked lists; presumed-label / presumed-base-row readings with counts; depth
  presence pre-check; no-label reason order).
- Time ordering: no M2/test or M2U/test output entered any v2 decision; K2 passed (1f4fd095dbd3); Test-L after seal.
