# M2 SENTINEL-Orbit, round 3: deviations 01 (2026-12-08)

## D-1. The FREEZE of commit c0606d7 is superseded before any claim

**What is superseded.** `docs/preregistration/FREEZE_orbit.json`:
- sha256 `1aa51a15cc5093bf0b69f99eec8cbd66f3059ed810d5af633cda99cdeeea7a41`;
- built from candidate `cc2d1376c8599c0a471ce4ffb319a0b4de1a1fb80a87198e697002b409bac903`;
- committed and pushed as GitHub `v2-rebuild` `c0606d7`;
- lead go: row `7c2e30de755c`.

**Why.** At the pre-flight of the `M2/test` claim (2026-12-08, about 02:52), the workstream found that the frozen scorer
seals only the seed-ensemble prediction:
- `predict_cells` takes `EO.satwq_mixture_embedding(ckpts, …)`, the equal-weight mixture of the 5 frozen networks,
  and writes only that mixture's quantiles and median.
- No code in `scripts/eval/orbit_test.py` or `sentinel/models/orbit/*.py` scores a single network.

The per-seed rule binds at every look:
- protocol §1 H1: "The gain must also hold for each of ≥ 3 seeds individually (point estimate), as §15.1 requires";
- RESEARCH_PLAN §15.1(iii);
- arch-v2 ruling R-5: "the v1 per-seed rule at every look applies to each frozen single network combined with the
  frozen blend exactly as FREEZE_orbit.json defines the reported model".

The test block is single-use and cannot be rescored. A look claimed under that FREEZE could therefore never have
evaluated a binding rule. **Lead decision: option B, HOLD** (coordinator message, 2026-12-08). Neither look was claimed.

**Evidence that no look was claimed** (command output, 2026-12-08 ~03:00; saved in
`sentinel_runs/orbit/round3/no_claim_evidence_20261208.txt`):

```
$ ls -la /home/bcheng/STOCKHOLM/sentinel_runs/orbit/test_looks/ /home/bcheng/STOCKHOLM/sentinel_runs/orbit/test_looks/M2_test/
/home/bcheng/STOCKHOLM/sentinel_runs/orbit/test_looks/:
total 12
drwxrwxr-x   3 bcheng bcheng 4096 Nov  9 17:26 .
drwxrwxr-x 126 bcheng bcheng 4096 Dec  8 00:50 ..
drwxrwxr-x   2 bcheng bcheng 4096 Nov 10 15:20 M2_test

/home/bcheng/STOCKHOLM/sentinel_runs/orbit/test_looks/M2_test/:
total 8
drwxrwxr-x 2 bcheng bcheng 4096 Nov 10 15:20 .
drwxrwxr-x 3 bcheng bcheng 4096 Nov  9 17:26 ..
$ registry rows of the two look experiments
{'orbit_TEST_dev_v5': 0, 'orbit_TEST_dev_v5_trackU': 0}
```

No `TEST_LOOK.json`, no `look_claimed` row, and no protected row was loaded.

**The validation fact this rule meets** (registry row `903323f1393c`, `orbit_val_dev_v5`; and
`orbit_arch_v2_lead_rulings_03.md` (ii)):
- ssl3 (the selected v1) against the val-selected MDN_B on `valxval_lake` chl-a: MdSA difference **−3.957
  [−8.944, 0.942]**, p = 0.115;
- **all_seeds_better False**: 2 of 5 networks beat MDN_B.

Neither configuration clears §15.1 on validation. The fix changes nothing about that. It makes the test look able to
evaluate the rule it is bound by.

## D-2. The fix (one regeneration)

All changes are in `scripts/eval/orbit_test.py`; the confirmatory ensemble statistics are untouched.
- **Sealing.** `predict_cells` seals, beside the ensemble mixture, each frozen network's own quantiles and point
  prediction, as `seed|<target>|<s>|…` columns plus `seeds.json`, for both looks.
  - The networks' mixtures come from splitting the ensemble mixture, whose components are concatenated network by
    network (`seed_mixtures`). No extra inference is run.
  - The confirmatory scoring reads only `pred|` columns, so it cannot see these.
- **Scoring.** `score_seeds` scores each network against each claim comparator, in every cell and target above the
  label floor, stratum `all`, on exactly the rows of the confirmatory paired comparison. `seed_summary` gives
  `all_seeds_better` per (cell, target, comparator): every sealed network beats the comparator, and at least 3 were
  scored.
- **Registration** (E1 rules): one row per network × comparator (`SENTINEL:seed<s>` /
  `mdsa_diff_vs_<comparator>`, no CI), and one `n_seeds_better_vs_<comparator>` row per cell, with `all_seeds_better`
  in `extra`. Every value is finite-validated before anything is printed or written. A missing column is a declared
  skip (`per_seed_not_sealed`), and so is a network with fewer common rows than the floor (`seed_below_floor`).
- **Tests:**
  - `tests/test_orbit_perseed.py`, 5 tests. The confirmatory statistics with and without seed columns are
    identical.
  - The earlier orbit tests pass, apart from `test_orbit.py::test_freeze_file_absent_in_repo`, a development-time
    invariant that fails whenever a FREEZE file exists.
- **Candidate:** regenerated once.
  - Old `cc2d1376…` → new `3a7eab0b305fe2d42c278040c030c021458d05d38abaa25af7a3b80fa0244745`; scoring code `06e38458059672705443a96eb9a6e1d53c8efcfaa0afad154e88b71aa27ef32a` → `82dc0acaddc97be8bb39c9051bb84ab9a3c92c676e76df29af5dff906c850e9b`.
  - Every other key, data pins and environment included, is byte-identical.
  - Script: `scripts/adhoc/orbit/orbit_r3_regenerate_candidate_v3.py`.
- **Next:** a focused re-review of the diff, then a new FREEZE, commit, push and a new go.

**Development check of the new code** (val cell, development rows only, B = 100, nothing registered): dry run
`test_looks_dryrun/r3_perseed_check`. It sealed 120 `seed|` columns, one per target × network × statistic, and scored
them. Its per-seed summary reproduces the validation fact above: chl-a against `mdn_b[mdn_b12_5k_lin]` has 2 of 5
networks better, `all_seeds_better` False.

**Atlas** binds its own copy of the §2.1 recipe to the candidate on disk (lead message 2026-12-08), so
`configs/orbit_v3/atlas.yaml` now names the new candidate, and the code pin is re-registered.
