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

## Incident I-1 (2026-12-14): a test mutant wrote a synthetic stub under sentinel_runs (removed; no record affected)

- **When / where:** 13:16:46 EST, during the binding-MDE helper's mutation testing of
  `scripts/adhoc/orbit/orbit_r3_m2l_power.py` (not yet reviewed, pinned or run). Mutant `scratch_check_off` disabled
  the `--dry-run` scratch-only guard; test `test_dry_run_scratch_only_and_no_registry` (inputs, compute and stamp
  check stubbed, tmp registry) then wrote `sentinel_runs/orbit/v3/m2l_power/binding_mde.json` (0444, 9,219 bytes)
  and its directory.
- **Contents:** the synthetic test record only: mode "dry-run", code_pin_row null, stub input shas ("ffff…",
  "aaaa…"), fake MdSA 30.0, n_rows 1000. No real validation number, no Test-L or test-role value.
- **Removal:** the helper confirmed the stub contents, then `chmod u+w`, `rm`, `rmdir` (it would otherwise have made
  the real run refuse as a second run). Nothing else changed; side effect: the mtime of `sentinel_runs/orbit/v3`.
- **Registry:** not modified (105,210 lines; last row 79fd5fea4b0b; 0 rows m2l_binding_mde / m2l_power). Verified
  independently by the lead. Nothing newer under docs/ or results/.
- **Fix:** the test monkeypatches `paths.RUNS_ROOT` to a tmp directory with `--out` under it, so a disabled guard can
  only write into tmp; the mutant is re-run against the fixed test. The reviewer checks that no other round-3 M2L
  test (look, comparators, draw, D3, power) can reach a real runs/docs/registry path under any guard mutant.
- **I-1 follow-up (test isolation):** tests/test_orbitv3_testL_draw.py now redirects DR.REPO / OUT_CSV / OUT_JSON to
  tmp and stubs log_result to raise (129ca06c → 48ef4725; draw script unchanged be131e96; no pin lists the test sha).
  The comparator test file follows after the --write / O44 / K2 re-check / O42 re-exam steps (lead ruling); the
  power test file is fixed by its helper before its review.
- **2026-12-14 15:12, --write STOP condition:** comparators_L SHA256SUMS 4434349d ≠ dry3 38ff9a18. All 72 model files
  identical; manifest/parts differ only in run metadata (fit_seconds, mdn_gpu 3→8, mode, script sha b00dd1e9→2dd18694
  and the O44_DISCLOSURE string); dry3's SHA256SUMS (12:17) also lists parity.json/val_preds.npz. The expectation of
  a byte-identical SHA256SUMS was wrong (M2's error, also missed in review N-3). Reported to the lead; finalize left to
  complete its prediction-sha comparison; nothing further run.
- **15:53 --write finished:** parity.json 2aef1e63 passed (46/46; same_as_dry_run 24/24; pred_sha256 map identical
  to dry3); val_preds.npz byte-identical to dry3 (f3949367); 72 model files identical; final SHA256SUMS 8a817e6b (78
  files, re-written after parity.json, as dry3's was). Differences: run metadata only. Awaiting the lead's acceptance.
- **O44 driver (O45):** scripts/adhoc/orbit/orbit_r3_m2l_o44.py 95564f1a (review 96b7feac PASS; tests b75bce08 → after
  N-1/N-2 c12b25cb, 19 pass); pin writer 6400a44d (one SETS line); code pin ff282528bab0; lead stamp 9eb4e592c2cd
  (R-1 option (i): the record cannot carry the stamp id without changing the pinned driver; cited here). --plan
  pre-run 19:37 (driver c0b560cf, informational); --register once 19:46:56.

## Incident I-2 (2026-12-14, ~19:44 EST): an in-place mutation attempt on a pinned, stamped file (blocked by 0444)

- **What:** to confirm review notes N-1/N-2, M2's mutation harness tried to write mutants into
  `scripts/adhoc/orbit/orbit_r3_m2l_o44.py` in the repo (restoring it afterwards). The file had just been pinned
  (ff282528bab0), stamped (9eb4e592c2cd) and set 0444 by the lead. The write and the restore both failed with
  PermissionError; the driver stayed at 95564f1a (verified). The same harness pattern had earlier run in place on
  this file before it was pinned (19:3x, restored byte-identical, sha verified).
- **Effect:** none; no file changed, no run used a mutant, no registry row.
- **Rule (lead, from now on, M2 and every helper):** mutation testing happens ONLY in a scratch copy of the tree, never
  on repo files. The N-1/N-2 mutants were re-run in a scratch tree (`scratchpad/o44_mt`).
- **I-2 follow-up (binding-MDE helper):** its earlier harness also mutated the then-unpinned
  scripts/adhoc/orbit/orbit_r3_m2l_power.py in place (12:50–13:35 on e6ac4ca4; a chunk from 19:41), restoring in
  try/finally with a sha assert after each mutant; the test file was never touched. Stopped 19:47 by SIGINT (finally
  restored). Files verified: script dbb06a05, test 4a0b58f7, no mutant text. Mutation now in a scratch tree only.
- **20:41 O44 REGISTERED:** rows 930b446fd0e8 (o44det gbm_hist chl-a K2-cell MdSA 87.99216804599655 = K2) and
  d3976c9d1dad (r10#o44 85.47566269835983 = K2); record m2l_o44_recheck_20261214.json 8aa73bcc (0444). K2 re-check
  PASSED (units 70.5–71.2 vs best comparator 85.48 chl-a; 26.2–26.6 vs 31.83 Secchi); O42 re-exam PASSED (chl-a 2 cell
  / 1 scored row excluded; Secchi 4 / 0). --plan pre-run identical except "mode" (its script_sha256 field reads
  95564f1a although c0b560cf executed: the driver hashes its file at compute time; scratch only). Stamp 9eb4e592c2cd.
- **I-1 follow-up (comparator tests):** tests/test_orbit_r3_m2l_comparators.py aa3fb67c → d463e3a6 (tests only;
  autouse _isolate: RUNS_ROOT and OUT_REAL to tmp, log_result raises, real comparators_L tree asserted unchanged after
  every test; 62 pass). 5 guard mutants killed in a scratch tree with real bundle/registry/repo script unchanged.
- **21:36 binding MDE REGISTERED** (`orbit_round3/m2l_binding_mde`, 18 rows; control 690d216bc80f; pin b5b32ef2f824,
  stamp cddc86c7667e; record binding_mde.json f0a6065f = dry run): chl-a af5b09c90a37 13.3134 (gbm_pooled) > 5.0,
  Secchi 0653d1f0d8b5 10.3296 (hanly) > 3.5 -> both DESCRIPTIVE. Test-L held unread (lead determination pending).

## B-9. Round-3 close, 2026-12-14/15: Test-L HELD unread

- **Test-L preparation (no Test-L value read):** O39 draw (pin `01a9ceafe8f3`); D3 RFs after Hanly 2025 / Rubin 2021
  (code pin `eb2d16bb5a1f`, stamp `3933f7dfe43f`; copy pin `434c7a51058c`; K2-cell MdSA rows `6eb219a21bd3`,
  `15034a2dd04e`, `4faed9704ae1`); M2L comparator bundle (pin `592a91580e16`, stamp `79fd5fea4b0b`; accepted by O45
  `3ad07af16478`; test isolation stamp `1967bad58f98`); O44 rows `930b446fd0e8`, `d3976c9d1dad` (driver pin
  `ff282528bab0`, stamp `9eb4e592c2cd`): K2 re-check and O42 re-exam PASSED.
- **Binding MDE** (`orbit_round3/m2l_binding_mde`; pin `b5b32ef2f824`, stamp `cddc86c7667e`): chl-a `af5b09c90a37`
  13.313 > 5.0, Secchi `0653d1f0d8b5` 10.330 > 3.5: both DESCRIPTIVE.
- **Lead determination `223dae4d5f0f`** (erratum `4e05185193d4`: the Test-L lock is `a30682101bb1`, not the Test-S
  stamp `aa6e349af192`): `M2L/test` HELD, not spent; effects, estimand and A3 unchanged; any future use needs a new
  stamped amendment and a fresh binding MDE before any Test-L read.
- **Round 4:** options note (accepted) — no powered Landsat route under the stamped effects; model plan PARKED on
  priority grounds (review `c0b64829…` PASS WITH CHANGES; M-1: the "oracle floor" is a proportional-gain reference,
  not a bound, so confirmatory power is open).
- **Closing record:** `docs/preregistration/orbit_round3_deviations_02_closing_20261214.md` (every O-ruling,
  incident and disclosure).
- **Orbit's round-3 result** is the `M2S/test` chl-a "State of the art" label (determination `60baad57f53c`), reported
  only in its stamped wording.
