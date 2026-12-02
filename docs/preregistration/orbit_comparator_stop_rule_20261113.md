# M2 SENTINEL-Orbit — comparator campaign: completion and stop rule

**Written by M2:** Fri 13 Nov 2026, before `select` runs and therefore **before any comparator validation number
exists**. The registry holds no row of `orbit_v2_cmp_dev_v5m` other than per-job `cpu_hours` compute records at the
moment this file is written; the first validation number of any comparator member is produced by the `select`
stage, which the script refuses while the arm configuration files name no fit scheme (R-19).

**Status:** a rule, fixed in advance. It adds no family, drops none, changes no threshold, hypothesis, comparator
list or cell. It states only what "the comparator campaign is complete" means, what happens when a family cannot
be fitted for a claim target, and what stops the campaign. Where it and a stamped text differ, the stamped text
wins: `orbit_arch_v2_amendment.md` (`5001373da42652…`), `orbit_arch_v2_lead_rulings.md` (`0a554541e465cc…`),
clarification 01 (`34f85b83fe8580…`), lead rulings 02 (`61a3e4cbcba834…`), gate rulings
(`05c76481f715e670…`).

## 1. The members the campaign owes, counted

Data version dev_v5m (build row `d7bab2a30ee1`), fit scheme `base`, v1 selection row `cd8afa764afb`.
Ten heads (four base targets + six new), seven of them claim targets (the four base plus TP, TN, DOC).
R-14b gives the six new targets two censoring variants; a base target has one.

| Stage | Members owed | Arithmetic |
|---|---|---|
| `knn` | **28** | 7 claim targets × 4 values of k |
| `desc` (§6.4 block) | **17** | global median 7 + index algorithms 4 + MDN-GLORIA 4 + MDN-official 2 |
| `season` | **160** | 16 grid × (4 base × 1 variant + 3 new × 2 variants) |
| `gbm_single` | **768** | 48 members (3 feature sets × 16 grid) × (4 base × 1 + 6 new × 2) |
| `stack` | **30** | 3 feature sets × 10 heads (out-of-fold, §3.5's five role-block folds) |
| `gbm_stacked` | **480** | 48 members × (4 base × 1 + 3 new × 2), claim targets only |
| `mdn` | **144** | 18 joint-head configurations × 1 unit + 18 single-head configurations × 7 claim targets |
| **total** | **1,627** | |

A member is **done** when its `.npz` exists under the fit-scheme root and its stored `rows_sha` matches the loaded
rows. A member that a family cannot fit for a target is still written, carrying `skipped` with the reason, and is
counted as done for completion but as **absent for that target's family** in §3.

## 2. Completion

The fitting campaign is **complete** when every member above exists for the registered fit scheme and every stage
marker is present. Completion is a file count, not a judgement: 1,627 member files and seven stage markers.

`select` and `finalize` are **not** part of completion. They stay refused until R-19 is met (the arm files name a
fit scheme), and under K-2 they refuse any family whose scheme differs from the arms' value.

## 3. A family that cannot be fitted for a claim target

Per lead rulings 02 condition (c), **a family absent for a claim target is a gap to report, never a saving.**
Concretely:

- If every member of a family is `skipped` for a claim target, that family is **absent** for it. The campaign does
  not substitute another family, does not drop the target quietly and does not proceed to a claim on it.
- The absence is registered as a count before any score of that target (conditions (f) and (h)), listed beside the
  scored targets, and reported to the lead with the reason, the member count attempted and the stage.
- A claim target that loses a **claim** family (MDN_B, GBM, kNN, MDN_B + GBM average; plus season + location GBM
  and the trophic chain for TP/TN/DOC) cannot carry an intersection–union endpoint, so it is reported descriptively
  and the lead decides whether the family leaves or the target does. Neither happens on my own authority.
- A claim target with no quantified row in its selection cell is recorded as **skipped** only on a count decided
  **before** any score of it, with count and cell registered (condition (h)). "Skipped" is a statement about data
  availability and never a route for a target that scored badly to leave the table.

## 4. What stops the campaign

1. **Wall-clock bounds**, declared 2026-11-13 16:36 EST and accepted by the lead: `gbm_single` ≤ 4 h (hard stop
   18:40 EST), `stack` ≤ 1 h, `gbm_stacked` ≤ 6 h, `mdn` ≤ 8 h, whole fitting chain ≤ 24 h from its 14:12 start.
   A stage that passes its bound is stopped and reported, not left running.
2. **Exit 75** means a single invocation's 110-minute budget ran out mid-stage. It is **not** a failure: the same
   command resumes, members already written are not refitted, and the chain runner repeats the stage. Up to 40
   budget windows per stage; beyond that the chain stops and reports.
3. **Any other non-zero exit** stops the chain immediately and comes to the lead with the stage, the exit code and
   the log. Nothing is retried blind.
4. **R-25**: fewer than 60 GB free on `/` before a stage stops the campaign there and is reported.
5. **A stalled chain**: the watcher trips on "no stage process alive while stages remain" and is re-armed in the
   same action that reads stage state. A chain that advances only on a notification stalls silently the first time
   one is missed; this one cannot.
6. **A changed fit scheme** (K-2): if the registered v1 selection's scheme ever differs from the arms' R-19 value,
   every family is refitted in full under the arms' value, first-fit rows are kept and marked superseded, and no
   member choice, hyper-parameter, early-stopping round or stacking weight is carried over.

## 5. Conditions this campaign runs under (restated so the rule is self-contained)

- **(c)** the per-claim-target family list is `orbit_comparator_family_list_20261112.md` (`36c0162970252911…`);
  no family is fitted for a claim target that the stamped rows do not require, and none is missing.
- **(d)** the MDN_B imputation median is computed on the **fit cell only** and registered with the comparator run
  record; the same rule applies to every member and every arm.
- **(e)** stacking features are out-of-fold **without exception**, on §3.5's five role-block-grouped folds.
- **(f)** the Track N selection-cell counts were registered **before any score** (row `da475214978b`: TP 1,418 rows
  / 111 blocks → `valxval_lake`; TN 740 / 53 → `valxval_lake`; DOC 99 / 24 → `valxany_lake`).
- **§6.4 descriptive block**: index algorithms, global median, MDN-GLORIA, MDN-official are fitted and reported,
  never claim comparators, never in a Holm family, columns prefixed `cmpd:`.
- Every dev_v5m number reported from this campaign carries the shared-scene disclosure and the sentence that the
  identifier audit does not settle the pixel-leakage question.
- Compute (K-3): ≤ 6 threads per job, at most two of my CPU jobs at once, CPU-hours logged per job, a member is the
  unit of resumption, GPU jobs name an explicit permitted card list **and** a memory figure.

## 6. What the campaign does not decide

Nothing here selects an arm, labels a result or carries anything to test. The arms' validation numbers wait on
R-19; §3.7's kill criterion (A1 carried only if ≥ 2 MdSA points better than v1 on **both** validation chl-a and
Secchi, `valxval_lake`, common rows), §3.6's selection rule, §2.6's MDE rule and §15.1's label bar are stamped and
unchanged. If no arm clears §3.7, the honest end of this round is "no arch-v2 arm carried to test; comparators and
the descriptive block reported", and that is the result to deliver.
