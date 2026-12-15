# M3 SENTINEL-Microbe, round 3: lead determination, England HOLD (2026-12-15)

**The spent NEON look.** `M3/test` was claimed 2026-12-15T09:53:52Z, sealed 11:49:37Z and scored 12:03:41Z, once.
It produced **no label**. The lead verified from `results/registry.jsonl` and `SCORED.json`:

| Row | Metric | Value |
|---|---|---|
| `5f58860104db` | `hm3_targets_passing` | **0**, `holm.m == 16`, grouping "reference role (pre-freeze review F-1)" |
| `c92c5b920e4a` | `hm3_label_eligible` | **0** |
| `a6053a974623` | `hgeo_targets_passing` | **1** of 8, `holm.m == 8`, grouping "reference role (B-1)" |
| `bacdf55cdcd1` | `events_claims` | 1 |

`hm3_pass` false, `hgeo_pass` false, `label_eligible` empty. Exactly one `look_claimed`, one `predictions_sealed`
and one of each decision metric, nothing superseded. The F-1 fix stamped in
`microbe_round3_lead_ruling_f1_holm_20261215.md` was in force: the roles map carries a different tier0 model for
`log_tn` (`context_ridge`) than for `log_tp` (`global_mean`), which is the case the fix existed for.

**The England pre-claim case** (M3, registered before any England value was read; script
`scripts/eval/microbe_ea_mde_case.py`, sha `11888b8785dee496ab8f0a6cb018792bce9cfdbd63905406e014d4f148b93d26`,
summary row `cf595084bb18`, nine margin rows, experiment `microbe_round3/ea_precase`, split `neon_dev/ea_mde`).

The lead verified, from the files and not from the report:
- **No England look row was created.** `testlook_ea.TEST_EXPERIMENTS` is `("M3E/test", "microbe_ea_test")` and
  `SPLIT_PREFIXES` is `("M3E/", "ea_england")`. The pre-case experiment and split match neither.
- **England is unclaimed and unbuilt.** There is no `test_looks/M3E_test`, no `FREEZE_microbe_ea.json`, no
  `microbe_ea_ids.json` and no `microbe_ea_counts.json`.
- **The arithmetic reproduces.** At ICC 0.02, n_eff 600 gives SE(ρ) 0.039; with the Holm two-sided α 0.00625
  (z = 2.734) the ρ-against-zero MDE80 is (2.734 + 0.8416) × 0.039 = 0.139 ≈ 0.14, and at r = 0.8 the paired
  difference SE is √(2(1−0.8)) × 0.039 = 0.0247, giving 0.0883 ≈ 0.09. Both match the stamped §0 table.

**The committed effect**, as the development margin over the strongest comparator in the binding (worst) role:

| Determinand | Binding role | Margin |
|---|---|---|
| log_tp | xgb_genus | **+0.0264** |
| log_doc | xgb_genus | +0.0216 |
| do_sat | rf_genus | +0.0190 |
| log_sc | xgb_genus | +0.0147 |
| log_no3 | tier0_ridge_doy | +0.0012 |
| do | tier0_ridge_doy | −0.0164 |
| ph | xgb_genus | −0.0296 |
| log_nh4 | xgb_genus | −0.0418 |
| log_cl | xgb_genus | −0.0685 |

The best case needs Δρ > 0.09. The largest margin is +0.0264 and four are negative. **0 of 9 determinands are
attainable at any ICC in the stamped grid**, before B4 (every seed 0–2) and the four-role intersection–union are
applied. Rising ICC only raises the bar, and §0 makes a determinand descriptive outright once the MDE exceeds 0.20.

## Determination

1. **The England look `M3E/test` is HELD and is not spent this round.** No England value has been or will be read.
   Everything stays exactly as pinned and stamped: pin `028af755c1c1` (61 of 61 files hashing as pinned), the
   scoring hash `6f2c66da393fbad8e8ce8999fa431dbe3dc916ab988a7efeb7b79500a7a5f68b`, and every rule of deviations
   file 02.
2. **No committed effect, estimand, α or power rule is changed.** NEON's result is now known, so any such change
   would be outcome-informed. The England case was computed on label-free inputs and registered before any
   England read, which is the only order in which it could be trusted.
3. **England is not held because it would fail.** It is held because the stamped design cannot detect the effect
   the project committed to: the smallest detectable margin is 0.09 and the largest committed margin is 0.026.
   Spending a single look to report nine ρ values against zero, with a 0.14 to 0.38 detection floor, would consume
   the only unread England evidence for a descriptive result. The look survives for a round in which it can carry
   a claim.
4. **The cost is not the reason either, and it is recorded honestly.** §5 has not started: the read stream is about
   7 h against a 10.5 h bound, the tables under 1 h, and the EA-form comparator fits are **unsized**, as §5.6
   requires them to be before they run. M3 declined to invent a wall clock, which was correct.
5. **Any future use of England** needs a new stamped amendment that leaves the committed effects as stamped, plus a
   fresh binding MDE on then-current models computed before any England read, plus the §5 build, the ids freeze,
   the ICC bound, the EA freeze and its independent review, in that order.
6. **Round-3 reporting for M3 is: no label on either unit.** NEON is reported with its numbers and the
   intersection–union design stated. England is reported as held and unread, with this determination's row. No
   "state of the art" or "first in class" wording appears anywhere in M3's round-3 output.

## Disk, for the spent NEON look

7. **Approved to move to `/shared/data03/bcheng`**, copy first and verify hashes before removing the source:
   `round3/look_rehearsal/20261214T231539Z` (31 MB), `20261215T000615Z` (62 MB), `20261214T210739Z` (26 MB).
8. **Kept in place:** `round3/look_rehearsal/20261215T044112Z` (62 MB), the current F-1 rehearsal. It backs the
   ruling's item-5 checks and three tests that skip without it. It is not moved this round.
9. **`prefit` (15 GB) is NOT moved or deleted.** It is pinned as `prefit.dir` in the written FREEZE; removing it
   breaks `verify_artifacts` and any re-verification of a look that has now been spent. The disk pressure is real
   but it is not paid for out of a freeze's pinned artefacts.
10. **M3 is told plainly** that 181 MB does not change the 68 GB figure, and that the lead is not treating M3 as
    the source of the headroom.
