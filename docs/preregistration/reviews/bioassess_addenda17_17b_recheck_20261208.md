# Independent re-check: M5 SENTINEL-Biota round 3, code-pin entries addendum_17, 17a and 17b (stage A)

**Date:** 2026-12-08, 18:05–18:29 EST. Times are taken from `date` on the host.

**Reviewer:** the independent reviewer of `bioassess_addenda10_15_review_20261208.md`, re-checking stage A of the lead's
fix order (items A1–A7) before the G4 re-stamp.
- **Read-only.** I edited only this file, wrote no registry row and fitted nothing.
- **Tests and mutations** ran in scratch copies (`tree17`, `tree17.mut`); the four repository test files below are
  the only tests run in the live repository.
- **CPU rule:** 4 threads, `nice -n 15`, one test run at a time.

**No French label value was read.** I read:
- code, logs, registry rows and the G4 materials (the split's per-key target masks are label availability, recorded
  at G4);
- the locked biology **inputs** (method codes, record types and counts) to recompute the test keys;
- NRSA (US) chemistry for A4.

**Entries:**

| Entry | sha256 | Row | Registered (UTC) | Files |
|---|---|---|---|---|
| addendum_17 | `4c487506d5f889cadbfad3b61e29a206bb047f4c8d43bd822d539faa905bdd55` | `7c08f19bb8c2` | 23:05:22 | 220 |
| addendum_17a | `5877ca84f37a89db27a8f8c097f641f244f0bc03a4ca3ffb62ffe4c38e8be3d3` | `0934cdc0e5e6` | 23:08:01 | 221 |
| addendum_17b | `61d53b29c39052882a420393a6221f9eb8109f1cb40aa7dd53e5789e11b526d2` | `05a64c95a033` | 23:25:08 | 229 |

**Integrity of each entry:**
- Its row's `extra.files` equals its table.
- `codepin_sha256` equals the entry's hash.
- `pre_review = true`.
- All pins matched the files on disk at the check.

**Lead rows used:**
- A1–A1d: `ecbe4739dc25`, `68fd30fde4a7`, `ddb51fd0e9c0`, `f77356df1b7f`, `3b164cb3600a`.
- G2 re-stamp `9c5eced9f3c4`: codes `0ff690c7…`, lock `671e54ba…` unchanged.

## Verdict: **PASS** for addendum_17, 17a and 17b (stage A, A1–A7)

The lead may re-stamp G4 on:
- codes `0ff690c7db0c3402c0fba62eb899ff0c58194e305208065ee99d73c2baeeab04`;
- split `2eb3549a1b7d…`;
- power `8cb39628b165…`.

I recomputed the rebuilt split and power file independently, and both reproduce exactly (§2).

Nothing blocks the G4 re-stamp or the French fits. Two tests are weaker than their fixes: §4, items S1 and S2. One
correction to my review: A4's premise did not hold for these data (§3).

Open for stage B, unchanged:
- B1–B3, B5–B8;
- B4's per-file column check in `stored()`;
- B6 (`bens_top3` on the selection score, ruled);
- C1–C6 before the look.

## 1. Addendum_17: the A-stage fixes

| Item | Verified |
|---|---|
| **A1, codes entry** | `method_codes_g4_20261208` lists **24 pairs**. Each decision and token equals my expected list under A1–A1d: 17 eligible, 7 ineligible (13:726, 13:1497, 13:1021, 10:1019, 10:1498, 10:1536, 10:734); `unknown` for code 0 on both supports, `fr:206`, `fr:1458`, `fr:1500`. All 23 cited SANDRE records are pinned and match their hashes. Every `fetched_utc` is a real UTC time (the three `"200"` values are fixed). The count unit is stated. |
| **A1, filter and token** | `ffrance.operations` takes the modal code. It drops ineligible operations on both supports, maps an absent code to `unknown`, and stops on a code outside the list (`method_token`). The rebuilt inputs design records only eligible tokens. Invertebrates: `unknown`, 1029, 1025, 471, 707, 387, 704, 598, 1221, 1457. Diatoms: `unknown`, 1009, 675, 360, 206. |
| **A1d, test keys** | G3's test keys are lock test keys that are §3 operations (`locked_test_operation_keys`), and G3 now has a code-pin guard (D5). |
| **A1, design provenance** | `assert_design_codes` is called in `load_design`, by every fit stage, and in `build_dev`. It refuses a design built from another codes file, or without a G4 row for the current one. Rebuilding the inputs design removes a stale labelled design. The rebuilt `design_inputs.json` records codes `0ff690c7…`. |
| **A2** | `wapls2_dia` and `knn_mat_dia` fit on every labelled pool row with a diatom sample, diatom-only rows included. `_2a` keeps the rows that have both assemblages. Parity uses the new `n_dia_rows_of_7`. |
| **A3** | The `+aux` block is fitted on the variant's own pool: French rows for `@fr`, UK + NRSA for `@nrsa`. It is cached per learner, pool kind, track and unit, with an exact row match. No UK-fitted column, and so no UK-only target (TON, alkalinity), reaches a France-only model. |
| **A4** | NRSA non-detects take the visit's detection limit, then the floor, and only development visits are read (D4). The analyte names match NRSA's `chemistry_long`. See §3 for the real-data result. |
| **A5** | `distinct_pair` skips a combination equal to either of its single changes (`+dia` with `+dionly`). |
| **A6** | The MEMLM pass deadline counts from process start. A unit starts only if its cell's longest unit fits before the deadline (otherwise 40 min is assumed). Passes are 90 min. Unit outputs are written atomically: partial file, then cost record, then rename. A leftover output without its cost record is redone, and the lanes resume on exit 124. |
| **A7** | Pinned: the F-Z #7 and #10 checkpoints with their sidecars, `sentinel/core/gpu.py`, the 23 SANDRE records, the A1–A1d rulings and the review. The checkpoints' training ids are UK rows only: `ma_zs` 212,503 (`uk`, `ukd`) and `ma_zs_inv` 198,484 (`uk`), with no `fr:` id. `design_inputs.pkl` (`109a8976…`) is pinned by 17b. |
| **B4 (early)** | The shared MEMLM prediction files are written under an exclusive `flock`, by atomic replace. A synthetic race of two writers on 300 unit files, adding different targets: **0 lost columns with the lock, 2 lost without it**. |
| **D1, D2, D4, D5** | D1: the CPU counter counts orphaned refs passes. D2: the correction to addendum_15 is recorded. D4: parquet filters on development visits. D5: the G3 rows carry `pre_review` and the code pin (21 rows under 17a). |
| **C5 (record)** | `power_f_v1.json` records `family_size_m = 2 × confirmatory cells` and its rule. |
| **Launchers** | `postg4_17` stops after the references: no variant plan, region-offset model or table before stage B. It stops on a worker's non-zero exit, and every step names the pin. `memlm_lanes_17` waits for `postg4_17`, uses 90-min passes and resumes on exit 124. |

**Addendum_17a** differs from 17 only as follows:
- it unpins G3 counts, the split and the power file;
- it adds `bioassess_r3_rebuild_17a.sh` (G3, split, power; it refuses an inputs design without codes provenance),
  its registrar and its 2 tests, and the addendum_17 document;
- no file changed.

**Addendum_17b** adds pins only:
- the rebuilt `design_inputs.pkl` / `.json`, G3 counts (`23c8ceed…`), split (`2eb3549a…`) and power (`8cb39628…`);
- the addendum_17a document, its registrar and its 2 consistency tests.

**Archives.** The G4-stamped files of row `71ea17f96594` are archived read-only in
`round3/g4/archive_g4_71ea17f96594_20261208/`, and also as `*_pre_a17*` copies. All match byte for byte: split
`97058746…`, power `a1e1865d…`, codes `5a881722…`, G3 counts `fbbb5f55…`, codes tabulation `918d77cd…`.

**`assert_g4` refuses now** (StampError: the codes file changed), and so does `assert_design_codes`. Every French fit
waits for the G4 re-stamp, F-Z included. The UK-design worker is unaffected.

**Process note.** The first rebuild stopped at G3 at 18:10:18, because G2 stamps the codes file too. The lead
re-stamped G2 at 23:12:30Z, and G3 then ran.

## 2. The rebuilt split and power file, recomputed independently

**Method.**
- Start from the G4-stamped split (archive) and keep the keys that are §3 operations of the locked biology inputs,
  under **my own** 24-pair eligibility of each operation's modal code.
- Take the per-key masks from the stamped split, so no chemistry is read.
- Recompute the 1-km clusters over the kept stations (G3's connected-component rule).
- Recompute every cell with the stamped rule: MDE = 4.233 × SE × √(2,149 / n); confirmatory if n ≥ 650 and
  MDE ≤ 0.02.

**Keys** (10,725 → 10,210, 0 added). My expected key set equals the rebuilt split's set exactly. 515 were dropped:

| Reason | Keys |
|---|---|
| Not a §3 operation (no count record, < 3 taxa, or the qualification rule) | 194 |
| Ineligible code 726 | 319 |
| Ineligible code 1021 | 2 |

A1d counted 192 test keys with no count record. The other 2 of my 194 fail a further §3 rule (under 3 taxa, or the
qualification rule).

Kept keys are unchanged in station, date, fold, unit and targets.

**Clusters.** 6,138 test stations in 5,760 clusters. The split's cluster labels give the same partition as mine, and
G3's `n_test_clusters` is 5,760. The units are G1–G8, with no merge, as before.

**Power.** All 36 cells (18 track–target pairs × 2 metrics) equal the power file in n, MDE and the confirmatory flag.
The anchors equal the G4-stamped anchors, and `split_sha256` is the rebuilt split.

| Cell | Labelled test clusters | MDE | Confirmatory |
|---|---|---|---|
| F-A / F-Z nitrate-N | 4,541 | 0.017051 | yes |
| F-A / F-Z ammonium-N | 4,539 | 0.015431 | yes |
| F-T ammonium-N | 3,151 | 0.018521 | yes |
| **F-T nitrate-N** | **3,172** | **0.020401** | **no**: descriptive by the stamped rule (it was 3,343 / 0.0199) |

10 confirmatory (track, target, metric) cells, so **m = 20**. Both match the power file. M5's numbers are all
confirmed.

## 3. A correction to my review (A4)

On the NRSA development surveys, the censored results already carry a value in `chemistry_wide`:
- nitrate-N 14, ammonium-N 43 and chloride 1 censored rows, none with a missing value;
- the NaNs there are missing measurements: nitrate-N 74, ammonium-N 6.

So the A4 fix fills **0** values on the real data, and nothing was being dropped. The fix is a correct no-op, the same
as M5's own `target_frame` rule. The review's premise came from the `bio_nars` docstring and did not hold for these
surveys.

## 4. Tests

- **New and changed test files on tree17:** 44 passed.
- **Reverts.** Reverting each of the 8 changed source files to its addendum_16 version makes at least one test fail:
  8 of 8 covered.
- **Full pinned suite on tree17:** 221 passed and 1 skipped. One test failed only because the scratch tree has no
  registry; it passes in the repository. Together that is the 223 M5 reports.
- **In the repository:** `test_bioassess_r3_a17.py`, `_a17a.py`, `_a17b.py` and the real stamp-row test: 18 passed.
- **Single-fix mutations:** 15 run, 13 killed. The two survivors:
  - **S1 (Low).** The `+aux` cache's exact-match rule is untested. Reverting it to "reuse on a superset" passes the
    test, because the test changes the pool kind, not the rows. That rule is what stops a stale block from being
    reused after a design rebuild. Add a test that shrinks the pool.
  - **S2 (Low).** The B4 lock is untested. Its test stores sequentially, so removing the `flock` call passes. My race
    probe shows the lock matters (0 lost columns vs 2). Add a concurrent test.

## 5. For the G4 re-stamp

- **Re-stamp on:**
  - codes `0ff690c7…`;
  - split `2eb3549a1b7d…`;
  - power `8cb39628b165…`.
  Optionally also the addendum_17b document `61d53b29…`, as the first stamp included addendum_14.
- **After the stamp:**
  - the labelled design is built from the pinned inputs design `109a8976…`;
  - `postg4_17` and `memlm_lanes_17` may start;
  - MEMLM's confirmatory targets now come from the re-derived power file: F-A and F-Z nitrate-N and ammonium-N, and
    F-T ammonium-N.
