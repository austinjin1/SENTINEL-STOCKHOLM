# SENTINEL-Orbit: provenance of `scripts/train/orbitv2_units.py` (lead rulings 07, O28)

**Reviewer:** independent reviewer (AI-assisted).
**Opened:** 2026-12-09, 00:31 EST (05:31Z). **Completed:** 2026-12-09, 00:36 EST (05:36Z). Both times are from `date`.

**Authority:** `docs/preregistration/orbit_round3_lead_rulings_07.md`, sha `3fa6a57b…`, stamp row `22141bfb0b65`, written by the lead and matching disk.

**Rows at issue.** Both are in experiment `orbit_v2_val_dev_v5m`, and both were written at 05:06:06Z by `scripts/train/orbitv2_units.py`, sha `113e7d1c2a6d62befc5ce71d42249f1a70b257192921d3a6143c81bdc0dcee7b`.

| Row | What it records |
|---|---|
| `77cd2faf8442` | A1 kill: configuration `a1_c2`, passed 0. Gains are chl-a −1.62 and Secchi +0.62 against a margin of 2.0. The v1 reference is `FREEZE_orbit.json` `81ccfa2a…`, kind `frozen`. |
| `156efb5319a9` | v2 selection: `a0`. Candidates `['a0']`, tied `['a0']`, tie 0.05, `a1_passed` false. |

- **The command:** `orbitv2_units.py --arms a0 a1_c1 a1_c2 a1_c3 --v1-compare compare_satwq_v5_noaug_ssl3 --v1-reference docs/preregistration/FREEZE_orbit.json --register`.
- **What it wrote:** 404 rows, all in one run (05:05:34–05:06:06Z).

## Verdict: PASS

- The stamped bytes `89dce201…` **cannot be recovered**, so the file was verified against the text, as note `64d95f656935` did for `units.py`.
- The current file `113e7d1c…`, together with `units.py` `bd1c9ba3…` (in force by row `64d95f656935`), implements:
  - §3.6;
  - §3.7 with R-18a;
  - R-22.
- The run read development (validation-period) rows only, and no look file.

## 1. Can the stamped version be recovered? No.

**The stamp map.** The arch-v2 stamp row `51a841e48437` (2026-11-10 23:59:11Z, which is 18:59 EST) maps `scripts/train/orbitv2_units.py` to `89dce201ed3e…`.

**The current file.**
- `mtime = ctime = 2026-11-10 20:27:24 EST`. That is 88 minutes after the stamp, and 4 minutes before `units.py` (20:31, `bd1c9ba3…`).
- Because a content change always updates `ctime`, the file has not changed since. It was therefore `113e7d1c…` when the rows were computed.
- It entered git in `0dfd3d2` (2026-11-12, "stamps, lead rulings…") and has not changed in git since.

**The search for `89dce201`:**
- **git:** all 4,478 blobs in the object store, including unreachable ones, hashed with sha256. No match, and no match for `units.py`'s stamped `032ca532…` either.
- **disk:** 123 copies of `orbitv2_units.py` under the repo, the runs root and every scratchpad. All are `113e7d1c…`.
- **archives:** no code archive (`tar`, `tgz`, `zip`) dates from the stamp window.
- **Why it cannot exist:** the stamp row itself says "Git commit deferred (commit hold)". The stamped bytes were never committed.

## 2. The current file against the text

| Text | Implementation (`orbitv2_units.py` → `units.py`) | Run |
|---|---|---|
| **§3.6.** v2 = lowest validation chl-a MdSA (3-unit ensemble, `valxval_lake`) among A0 and, only if A1 passed its kill, the A1 configurations. A tie within 0.05 goes to the simpler arm, in the order A0, c3, c2, c1. | `U.select_v2(chla, a1_passed)`. Candidates are `a0`, plus the A1 configurations only when `a1_passed`. `TIE_POINTS = 0.05`. `ORDER = (a0, a1_c3, a1_c2, a1_c1)`, and the first tied arm in that order wins. `chla` is `arm_score` (model `<arm>:arm`, cell `valxval_lake`, target chl-a). | `a1_passed` false, so the only candidate is a0, and v2 = a0. Atlas, the only other arm that could have entered, was killed (row `e1f42e0a773e`, `kill_rule_passed` 0). |
| **§3.7.** A1 carries only if its lowest-chl-a configuration is ≥ 2 points better than v1 on **both** chl-a and Secchi (`valxval_lake`, common rows). Otherwise v2 = A0. | `U.a1_best` takes the lowest chl-a configuration over all three (an exact tie goes to the simpler one) and refuses a partial set. `U.kill_criterion` computes gain = v1 − A1 and requires ≥ `KILL_MARGIN_POINTS` (2.0) on (chla, secchi). The MdSAs are taken by `U.paired` on the common rows of `U.score`. | `a1_c2`: −1.62 and +0.62, so it fails. |
| **R-18a.** The reference is the reported v1 model in `FREEZE_orbit.json`. If the kill was first computed against a candidate, it is recomputed and the stricter outcome stands. | `--v1-reference` is required together with `--v1-compare`. Its kind is `frozen` only for the lead's `FREEZE_orbit.json`, and its sha256 is recorded. `--kill-first` and `U.kill_stricter` exist for the candidate case. | Kind `frozen`, `81ccfa2a…`, so there was no earlier candidate computation (`r18a` null). The v1 predictions are `compare_satwq_v5_noaug_ssl3`, whose recorded argv names exactly the FREEZE's 5 networks: verified in `orbit_atlas_selection_k2_review_20261208.md`, with weights unchanged and no blend. |
| **R-22.** Registered code, no discretion, and no per-row, label, per-lake or per-block result of M2/test or M2U/test. | The kill and the selection are pure functions of validation scores. Both refuse partial inputs, and no threshold, arm set or reference is a free parameter: `--arms` defaults to all four, and the v1 reference is named by sha. The script reads only the stamp gate, the arm files, the arms' prediction files, the dev_v5 development cache and v1's validation predictions. It never touches `test_looks/`, `testlook` or a protected row. | The arm set was complete and the reference frozen. `--n-boot` (default) affects only the reported CIs, never the rule. |

**The R-22 time order.** Both rows postdate the scoring of both v1 looks. R-22 permits this because no look result enters: the rule reads none.

## 3. What the run read

- Every one of the 404 rows is a development cell of dev_v5m:

| Cell | Rows |
|---|---:|
| `valxval_lake` | 212, including network-level rows |
| `valxany_lake` | 64 |
| `valxval_nonlake` | 64 |
| `trainxval_lake` | 64 |

- Each row's note reads "validation (development) cell; NOT a claim; test never scored".
- **Inputs, from the code:**
  - `PL.load_dev("dev_v5", scheme)`, whose `guard.check_rows` refuses protected rows;
  - `U.assemble`, which reads the arms' predictions on development rows outside the fit cell;
  - `val_row_preds.parquet` of the v1 validation run.
- The kill and the selection use `valxval_lake` only.

## Notes

**I-1.** Neither `orbitv2_units.py` nor `units.py` is in any code pin. The latest pin, `d48a0d370d66`, contains neither. Pinning both would close the record before any recomputation that O28 item 3 might require.

**I-2.** The lead's disclosure for `units.py` (row `64d95f656935`) applies to these rows as well. They were computed with post-stamp bytes of both files: `113e7d1c…` and `bd1c9ba3…`.

## Evidence

- The git blob scan and the copy search were run inline.
- The rows were read from `results/registry.jsonl`.
