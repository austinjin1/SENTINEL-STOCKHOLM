# Round 3: lead rulings (2026-12-07)

This file answers the phase-1 plans in `docs/plans/round3/M#_round3_plan.md`. Rulings for M2 and M7 are appended
when their plans arrive.

**What a GO means.** It authorises the workstream to write its round-3 amendment,
`docs/preregistration/<code key>_round3_amendment.md`. Validation numbers on a new arm still wait for the lead's stamp
of that amendment.

**What can start now.** Closure, reference and data items marked **NOW** start immediately: they sit under existing
stamps or touch no new arm.

## A. Cross-cutting rulings (all workstreams)

**A1. Scope.**
- M1–M7 only.
- Fuse, Sim/causal, the AEGIS apps, the Console and the live trial stay paused.

**A2. Test blocks powered by design (new round-3 blocks only).** A new block may declare a *unit-balanced* primary
estimand, under these conditions:
- **Two allowed forms:**
  - a seeded draw of at most *k* rows per independent unit;
  - equal unit weights, i.e. a macro-average over units.
- **Declared before any fit.** The form, the unit definition, *k* and the seed are written in the amendment before any
  fit on the round-3 universe. The choice is justified from counts only.
- **Frozen with a hash.** The draw is executed and frozen with its sha256 before any fit.
- **Labels stay unread.** Block label values are never read before the look.
- **Natural estimand beside it.** The natural row-weighted estimand is reported beside the balanced one, with equal
  prominence. A label needs both improvements to have the same sign; the natural one need not be significant.
- **Planning and inference.**
  - Planning MDEs use icc = 1.0.
  - Inference uses a cluster bootstrap over units with B ≥ 10,000.

Existing reserved blocks keep their stamped estimands. For example, M4's T1/T6a/T6b stay descriptive under F1.

**A3. Committed effect size.** Each labelled track states in writing, before its power table is computed:
- the smallest effect that matters;
- a justification from the field: published gaps, or spreads already measured.

A track whose MDE at icc 1.0 is above that effect is descriptive only.

**A4. Information rule and parity.**
- Each candidate names the information or inductive bias a tuned GBM cannot use, and ships the ablation that switches
  it off.
- Parity is mechanical: same rows, same inputs, same target constructions and the same row caps for every comparator.
  Diffs are logged per fold.
- Lesson from M5-X: comparators capped at 60k rows against a candidate trained on all rows is not parity.

**A5. Comparators.** Every labelled track includes:
- the strongest published method, re-run on our split from code we have actually opened;
- the strongest simple baseline, meaning a tuned GBM on the same data;
- the matched baseline-only ensemble, whenever an ensemble is credited.

**A6. Citations.**
- Only sources someone actually opened may support a kill, a claim or a comparator. Everything else is tagged
  `[UNVERIFIED]`.
- **Lead check, 2026-12-07:**
  - `github.com/StyrbjornKall/TRIDENT_2` exists and is Apache-2.0. It predicts EC50/EC10/NOEC/LOEC jointly, with an
    endpoint-ordering loss and a taxonomic-ranking loss. Its README mentions no censored likelihood and reports no
    metric.
  - The bioRxiv preprint (10.64898/2026.09.23.753795) is unreadable to automated fetches.
  - Zenodo 20470879 is real (CC BY 4.0), but it was deposited by Xu Wenhao (BUPT) and links no paper. "Huang 2026,
    *Molecules* 31:2203" is therefore unverified and supports nothing.

**A7. Provenance (review W3/W4).**
- Registry rows come only from script files under `scripts/` or `sentinel/`, never from `python -c` or stdin.
- Every run is inside `TrainingRun`.
- Agents never commit. The lead commits at milestones and asks the user before each public push, because governance
  requires a commit and a push before every freeze.

**A8. Compute.**
- GPUs 0, 1, 3–9, through the lock helper with `--min-free-mb`.
- Home GPUs (to avoid collisions; any idle GPU may be borrowed for under 2 h):

  | Workstream | Home GPUs |
  |---|---|
  | M1 | 0, 1 |
  | M2 | 3 |
  | M4 | 4, 5 |
  | M5 | 6, 7 |
  | M6 | 8 |
  | M7 | 9 |
  | M3 | any idle GPU |

- At most 2 h per job, with **no exceptions**: chunk long passes and looks.
- At most 6 CPU threads per job, and at most 4 concurrent CPU jobs per workstream (48 cores shared).
- Disk floor 60 GB; per-workstream caps as in `sota_campaign.md`.

**A9. Records backlog (review W1).**
- Each workstream drafts its missing RESULTS.md entries in a new file, `docs/plans/round3/<M#>_results_backlog.md`.
- The drafts use registry ids only and add no new numbers.
- The lead merges them into RESULTS.md.

## B. Per-model rulings

### M4 SENTINEL-Toxin

**D1: YES**, under A2, for the new blocks T7 and T8.
- T7's primary estimand is balanced at ≤ 10 rows per unit, with seed 20261207 and the natural estimand beside it.
- icc = 1.0 governs.
- The committed effect of **0.05 log10** micro-RMSE is approved.
- T8 carries a label only if its icc-1.0 MDE is ≤ 0.05. At *k* = 10 it is 0.0616, so T8 is descriptive unless the
  amendment defines it a priori on a wider species set that clears 0.05 from counts alone.

**D9: before the P1 stamp.**
- Clone TRIDENT_2 into the scratchpad. Do not vendor it.
- Establish from its training code whether NOEC/LOEC enter as censored or interval observations, or only as point
  targets with an ordering penalty. Quote the code.
- If it is points plus ordering, P1's novelty claim stands, scoped to "interval likelihood with ordering by
  construction".
- The user is asked for the PDF. Its ADORE number is not needed for T7.

**D2:**
- **P1 ChemTox-LADDER: GO**, cap 44 GPU-h, including the TRIDENT-2 retrain from source on the training side only.
- **P2: GO only as a second head on P1's trunk**, +12 GPU-h.
- The kill criteria are as written in the plan.

**D3: YES.** Add a **new** loader function or version that returns `censor_kind`; the pinned one stays untouched. R2
receives the censored rows by parity.

**D4: T2.** Finish selection on CPU under the standing order, freeze, and take the look as pre-registered. Report it
as it comes.

**D5: YES.** Build a new, versioned `ecotox_aquatic_v2.parquet` with the `ion1` fix, from a new builder version. The
pinned v1 stays intact.

**D6: YES, NOW**, for the P4 closure:
- the C2 fix, the fold-leak test, and the R3 re-run under `chemtox_arch_v3_select`, with superseding rows and a
  deviation entry;
- the missing published arms, including MMoE on GPUs 4–5;
- the three descriptive looks, chunked into jobs of ≤ 2 h. No > 2 h exception is granted.

**D7: licences.**
- TRIDENT-2 (Apache-2.0) is OK.
- Before use, verify and record in `docs/licenses.md`: TRIDENT-1 Zenodo, Viljanen Zenodo, EnviroTox and Web-ICE.
- The Xu/"Huang" deposit is not used (A6).

**D8:** the lead sets `chmod 0444` on the 28 pinned arch-v2 files.

**Kills:**
- **KILL:** `ted`, `timehead`, `rx_chemprop`, and the DEBtox baseline with its track.
- These rest on our own evidence: R1 wins T6 at 0.9208 within a 0.012 spread, and T6a/T6b are descriptive only. They
  do not rest on the unverified citation.
- **P3:** licence check and overlap audit only.

### M6 SENTINEL-Hydro

**B-2: verified by the lead.**
- `e97af854` (= git 9b4293e) → `be352230` (= 92e528c) adds `stop_on`. The default `"inner"` path computes exactly what
  it did before, while `"fit_holdout"` is the clean stop authorised at stamp `e5204edddc21`.
- **NOW:** run the byte-identity check of the default path. The lead then re-pins `B2_HASHES` at `be352230`.
- The Q̂ artefacts from the unsaved first edit (seeds 0 and 1) are **void**. Regenerate them under `be352230` with
  `stop_on="fit_holdout"`.

**EA protocol.**
- v1.1 (`317ca4e0`) binds. Any v1.2 content goes into the round-3 amendment.
- For `G_EFF_NO_READING`, the text governs ("at or below 4.0"). The amendment fixes the code to `<=` and adds a test.

**England.** Latitude and longitude are dropped for every model. This is decided now, before any England number.

**Residual diagnostic: RETRACTED.** It is in-sample for two of its three families. Write a short retraction note.

**NOW:**
- Score Track R (`M6R/cv_v1`) on CPU and report it.
- Finish discharge-input step 1 with the clean stop. Step 2 is dropped.

**Arms:**

| Arm | Ruling |
|---|---|
| **C1 δ-A2S-T** | **GO**. The US leave-one-region-out development gate comes first, and C1 runs only if it passes. |
| **C2** stack with matched control | **GO** |
| **C3** oxygen sag | Deferred; it starts only if C1 passes its gate. |

**Scoring and forcing.**
- England scoring may be group-balanced under A2 if the amendment declares it.
- The forcing default is gridMET for the US and ERA5-Land for England. That shift is exactly what C1's claim is about.
  ERA5-Land everywhere waits on the user's Copernicus account.

### M1 SENTINEL-Sonde

**NOW:**
- **Hourly IV pull approved**, for train- and val-role sites, up to 3 GB within the 10 GB cap.
  - Run `df` first and respect USGS rate limits.
  - Reserved new-site data is locked on download under the existing rule.
  - The legacy IV service shuts down on 2027-02-22.
- **Separate conda environment approved** for NeuralHydrology and Hy2DL, under a new name such as `sentinel_nh`.
  `sentinel2` stays untouched.

**SONDE-HX: GO.**
- Extend the M1-H Holm family to hourly DO, temperature and specific conductance, in the amendment, before any result.
- Comparators: a GBM with diel features, the Nearing-style hindcast–forecast model and MF-LSTM.
- Stop rule after fold 1, capping the loss at about 17 GPU-h.

**Chronos-2 member ensemble: GO** as a secondary arm with its matched control, +12 GPU-h.

**Other rulings:**
- **Step 1** is evaluated only after the round-3 amendment is stamped. The daily CV then stops.
- **Kill:** PhiDA-Lite and the daily Chronos-2-NWP arm. **Park:** StreamPULSE.
- **Disclosure:** the M6/test overlap with the M1 Test-A sites and years goes into the amendment, as counts.
- **EA transfer** waits for M6's split freeze.

### M5 SENTINEL-Biota

**NOW:**
- **Parity check first, on CPU:** an uncapped, tuned LightGBM against the stored M5-X predictions. It is reported as
  a post-hoc descriptive check, never as a re-claim.
- **French chemistry pull and the G3 feasibility gate.**

**Arms:**

| Arm | Ruling |
|---|---|
| **P1 BioSet-MA**, confirmatory on F-A and F-T | **GO** |
| Ensemble, as second candidate | **GO**, with its leave-BioSet-out and equal-size controls |
| **P2** zero-shot F-Z | **GO** |
| **P3** BioPFN and the TabPFN comparators | Wait on the user's TabPFN licence decision |

**Other rulings:**
- **MEMLMc comparator:** add it after its licence is verified and recorded.
- **`gpu.py` drift:** the M5 and M5-X records may be re-verified against their frozen copies. The drift is infra only
  and moves no number; the lead writes a note.
- **M5-X lead-record errors:** the lead writes an erratum file. The record itself is not edited.

### M3 SENTINEL-Microbe

**NOW:**
- `xgb_clr_tuned`: complete fold 18 under a re-derived time bound on CPU, then report.
- Write the NEON freeze candidate now, with the not-run list. No new arm joins the NEON look.

**Lead actions:**
- Write the deviations-03 stamp row after re-reading the file.
- Log the D1 provenance row.
- `chmod 0444` the five pinned files.
- Commission an independent review of the EA guard and its drivers, and of the GEO extension and candidate writer.

**Arms:**

| Arm | Ruling |
|---|---|
| **R3-A SeqShare-X** | **GO**, with its label-free gates first |
| **R3-B** | Licence and key checks only |
| **R3-C** | **NO-GO** |

**Round-3 amendment (file 04):**
- Approved H3 tightenings:
  - the strongest simple baseline frozen at the NEON freeze joins the England comparators;
  - WA-PLS;
  - the classifier-genus Warren recipe.
- OQ8 is closed on the published hyperparameters.

## C. Decisions only the user can make (asked separately)

1. A standing OK for the lead to commit and push (GitHub, and the HF `v2-rebuild` mirror) at each freeze.
2. The TabPFN-2.5/3.5 licence decision (M5 P3 and comparators), and the SPEAR tables (M5-F).
3. Optionally, a Copernicus account for ERA5-Land everywhere (M6).
4. Optionally, a go-ahead for the NEON dissolved-gas (GAS-3) download (M3).
5. Optionally, the TRIDENT-2 preprint PDF, fetched by browser (M4).
