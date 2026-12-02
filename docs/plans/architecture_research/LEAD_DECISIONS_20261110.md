# Architecture round v2: lead decisions (2026-11-10, 12:10 EST)

**Trigger.** User directive 2026-11-10: "deep research into these architectures ... build novel architectures and also
if simple ML is doing the best the task needs to be harder so more data more predictive targets".
**Inputs.** `M{1,2,3,4,5,7}_architecture_plan.md` in this directory (M6 and `SYNTHESIS.md` still being written).
**Written before** any result exists on any arm or track approved below. Nothing here lowers a bar: RESEARCH_PLAN
§15.1 and `sota_campaign.md` rules 1–8 are unchanged.

## Rules for this round (all workstreams)

1. **Amendment first.** Each workstream drafts ONE new file `docs/preregistration/<ws>_arch_v2_amendment.md`
   (never an edit to a frozen file). It holds, for every approved arm and track: the practical reason, the unseen
   test block, power from counts/metadata only, comparators with parity, configuration caps, the selection rule,
   and every gate or kill rule. The lead reviews and stamps it (sha256 + `<ws>/prereg_snapshot` registry row +
   git commit).
2. **Before the stamp** a workstream may write code and tests, build data (labels of protected rows: counts only),
   and run smoke tests on synthetic or train-only data. **No validation number on a new arm or track before the
   stamp.**
3. **References first.** The strongest published method (re-run here) and the strongest simple baseline, with the
   same inputs, labels, auxiliary targets and ensembling as the candidate, are built before or with the candidate.
4. **Nothing already queued is delayed.** Existing freezes and looks proceed; v1 results stay reported.
5. **Compute.** The plans assumed 2 shared GPUs. GPUs 0–9 are now allowed (lock helper, `--min-free-mb`, ≤ 2 h per
   job, never a GPU with another user's process). CPU ≤ 6 threads per job; load is ~40 of 48 cores, so prefer GPU
   work and keep CPU jobs sequential per workstream. Disk floor 60 GB free on `/`.
6. **Every arm and track is reported**, wins and losses, scoped to its track.

## M1 Sonde

- **Approved to build:** references R-NH (Nearing-style hindcast–forecast LSTM), GBM-NWP, PF-GBM, Chronos-2-cov
  zero-shot; candidates SONDE-HF (rank 1) and E2 with the matched baseline-ensemble control E2-B.
- **Gated:** PhiDA-Lite (gate C3) and Chronos-2-NWP, both by the step-1 information-use test (train-block inner CV
  only, decision rule as in plan §8).
- **Tracks:** H-1 (M1-N forecast mode with GEFS) approved subject to the HEAD-request size check; transfer only as
  stream-extract-delete, extractions < 1 GB, disk floor respected. H-2 (M1-H hourly DO / hypoxia hours) approved;
  the protocol must state that targets are hourly IV values themselves, so the failed IV→daily rule does not apply.
  H-3 forcing strata approved as secondary. H-5 StreamPULSE approved as secondary, lock-on-download, protocol
  before download. H-6 (EW-H1h) is **descriptive by default**; confirmatory only if the metadata-only power check
  written into the M1-H protocol passes, and always disclosed as defined after the IV-rule failure. H-4 waits for
  M6. H-7/H-8 unchanged.
- **Time-critical:** the amendment must be stamped before any NWP-based M1-N validation number exists.

## M2 Orbit

- **Approved:** Appendix A.1 (Test-S), A.2 (arms A0 and A1; caps A0 1, A1 3), A.3 (Track N: TP, TN, DOC), and the
  dev_v5m multi-target build. **Seed unit** = 3 inits (mixture average) + EMA is approved **only with parity**:
  every learned comparator gets the same 3-init averaging, and the GBM gets 3-seed bagging.
- **Gated / not funded yet:** A2 (gate as written), A3, A4, Track G amendments (draft them; no download yet).
- **The headline M2/test look with v1 is not delayed.**
- **Test-S is reserved from now** (see `sota_campaign.md`).

## M3 Microbe

- **Approved:** §8.1 items 1–3 and 5–6: GEO protocol (GEO-8) in the same sealed look as H-M3; reserve slots
  #6 NicheInvert (D1), #7 V4-MR (D3a), #8 NicheGeo-Phys (D2) only if the D1 gate passes, else stacking (D3b); the
  DNA-LM slot is dropped; the M3E multi-determinand amendment; GAS-3 amendment before its download; qPCR input
  amendment.
- **Ruling 4a (H4, EA-internal area-blocked):** approved as a separate conditional track. The EA-dev / EA-test
  partition is written to `microbe_ea_ids.json` before any EA label is downloaded. EA-dev rows are never used to
  train the NEON→England (H3) models. Any EA chemistry row that is a frozen M5-X test key is excluded from H4
  training.
- **Ruling 4b:** M6 is told about M3's EA use by the lead (no overlap: M6 reserves Hydrology-API sonde data).

## M4 ChemTox

- **On hold.** The M4 workstream session was stopped by the platform's safety system on 2026-11-10 and the user
  has not yet chosen how to resume. The plan is on file; nothing in it is dispatched. Jobs already queued run to
  completion unsupervised.

## M5 BioAssess

- **M5-X is left alone** (freeze candidate → dry run → pre-test review, as planned).
- **Approved:** the France block (M5-F; tracks F-A, F-Z, F-T in one look and one Holm family; F-E, F-MA secondary;
  F-TOX exploratory), BioSet-MA plus the TabPFN hybrid, cap ≤ 8 configurations. New-data cap for M5-F: 5 GB.
  UK diatoms and prior-365-day windows (on disk) may be used for development on allowed pool rows only.
- **Not funded:** full GeoNiche. TabPFN-2.5 weights need a human licence decision and are not used; the installed
  TabPFN v2 stays the comparator.
- **M5-F reservation** recorded in `sota_campaign.md`.

## M7 Lite

- **Approved:** label recovery (FNU, NTRU, SSC, censored rows) as a new data version; ANCHOR-Lite (rank 1) and
  WaterSet-Lite as its alternative residual branch; re-run published comparators (HydroVision-style DenseNet121
  regressor, CyFi-style LightGBM); track **P2** (rivers/sondes FNU turbidity at unseen water bodies).
- **Ruling on labels:** the frozen `lite_protocol.md` §8a rule stands for the national track. **No target-scoped
  label is added there after validation has been seen.** A scoped SOTA claim is possible only on P2, pre-registered
  before any result.
- **Gated / deferred:** CIR-Lite-R (calibration gate), SparK SSL, P3 France and P4 NLA.

## M6 HydroMet

- Pending its plan. Track R and the lever build continue.

## M4 ChemTox: update 2026-11-10 12:25 EST (replaces "On hold" above)

The user instructed the lead to resume M4 ("keep going we using fable 5.2 now"). A new M4 agent takes over from
`docs/handoff/chemtox.md`. Written before any result exists on T1, T6 or any new arm.

- **T2 (unseen taxa):** runs to completion exactly as pre-registered and is reported whatever the outcome. No
  architecture or configuration is added to it.
- **References first:** R1 monotone-constrained GBM on continuous duration, R2 interval-censored AFT GBM, R3
  multitask-by-stacking GBM, and the plan's R4–R5, on the full acute + chronic + censored frame.
- **New tracks approved:** **T1** (new primary; novel chemistry, blocked on ECFP4-Butina clusters at cutoff 0.4,
  held-out cluster block as in the plan) and **T6** (secondary; duration extrapolation, T6a/T6b). The T1 cluster
  file and its hash are frozen before any model, and before any embedding run, touches the split.
- **New targets approved:** chronic endpoints, the censored acute rows, and the acute-to-chronic ratio. The ratio
  is a reported output, not a §15.1 label, unless a pre-registered comparator exists.
- **Candidates approved:** concatenated pretrained-embedding features, TimeHead, TED (with ablations A1–A6), and
  MMoE as comparator and ensemble member. Caps as in plan §8.2: T1 384 searched configurations, T6 128, plus
  fixed baselines; every configuration counted.
- **H4 (BCF):** enters only as ablation A5 and only if its join/QC report lands first; otherwise dropped and
  recorded.
- **Amendment:** `docs/preregistration/chemtox_arch_v2_amendment.md`, covering plan §8.3 items 1–8, stamped by the
  lead before any fit on T1 or T6.
- **Compute:** GPUs 0–9 are available, so new work need not wait for the chemprop queue to drain.

## M1 Sonde: amendment stamped 2026-11-10 12:23 EST

- `docs/preregistration/sonde_arch_v2_amendment.md` (sha256 `6c7b169d…60226`) is stamped as written, with lead
  rulings R1–R5 and clarifications L1–L5 in `docs/preregistration/sonde_arch_v2_lead_rulings.md`
  (sha256 `7cbf3987…ac55`). Both files are 0444. Registry row `sonde/prereg_snapshot`, id `2921bb1ca000`.
- No validation number existed on any new arm or track at the stamp (registry and run folders checked).
- M1 is cleared to train: step-1 test, references, SONDE-HF, M1-H; GEFS pilot in a separate decode environment.
- **Stamp procedure, all workstreams (update to rule 1):** the git commit of a stamp is deferred while an
  environment pin of a pending look depends on the repository HEAD. Until then a stamp is: sha256 check, both files
  0444, and a `<ws>/prereg_snapshot` registry row. The commit and a public push must exist before any freeze on the
  tracks concerned.

## M6 HydroMet: rulings 2026-11-10 12:26 EST (replaces "Pending its plan" above)

Input: `M6_architecture_plan.md`. Written before any result exists on any arm or track approved below.

- **References first (approved to build):** R-TD (published top-down LSTM, re-run on identical data), G1, G2 PF-GBM
  and the physics family P. The grab-sample formulation for the GBMs in plan §4.0 is **mandatory parity**: the GBMs
  train on the same instantaneous rows as D1. R-EA is optional, descriptive, outside the cap, and last in the queue.
- **Candidates approved:** D1 GSO-MT (rank 1); D2 ThermOx-T temperature stage, subject to its smoke-test kill rule;
  the D2 DO stage only if gate G-DO passes; D3 stack with its references-only control stack. D4 is deferred.
- **Caps (two budgets, both fixed here; every configuration is counted in `configs_tried.jsonl`):**
  - **Architecture v2: ≤ 12 neural-network configurations**, as in the plan §8 table: D1 3 + 2 ablations (the
    "no auxiliary heads" ablation is dropped), D2 temperature stage 3 + 2 ablations, D2 DO stage ≤ 1 (gated),
    R-TD 1 fixed. GBMs: 3 per variant.
  - **Levers (EA-LSTM, `hydromet_sota_protocol.md` §4): ≤ 8** — C1a, C1b, C2a, C2b, C12 (gated) and lever 4 (≤ 3,
    gated). **Lever 3 (pretraining) is deferred and its 3 slots are retired**, not transferred: Caravan (≈ 25 GB)
    exceeds the data cap, and CAMELS-US forcings do not match the project's forcings.
  - Row A* of the lever protocol ("arch, within the remaining cap, ≤ 12 in total") is **replaced** by the
    architecture budget above. This raises the M6 total from ≤ 12 to ≤ 20 and is disclosed as a change. Facts at the
    time of this ruling (12:30 EST): the registry holds no lever or architecture result row; one lever run
    (C2a, seed 0) is in training and has not finished; the lead has not read its log.
  - Lever models are secondary arms. They can be the claim model of a track only through the claim-model rule
    written in the amendment before any result.
- **Ownership (no two agents edit the same file):**
  - *Lever engineer:* levers 1, 2 and 4, the EA England build and `hydromet_ea_protocol.md`; its existing files in
    `sentinel/hydromet_sota/*.py`, `scripts/{data,train,eval}/sota_hydromet_*.py`, `configs/hydromet_sota/C*.yaml`.
  - *Architecture engineer (new):* the amendment, references R-TD and the grab-sample GBM formulation, D1, D2, D3;
    new files only in `sentinel/hydromet_sota/{gso_mt,thermox,stack}/`, `scripts/{data,train,eval}/sota_hydromet_v2_*.py`,
    `configs/hydromet_sota/v2/`, `tests/test_hydromet_sota_v2_*.py`; handoff `docs/handoff/M6-hydromet-archv2.md`.
    It imports the lever engineer's modules read-only and consumes the EA build; it does not rebuild it.
  - *Track R and the event track:* unchanged; the queues run on their own. The lead assigns the scoring step when
    they finish.
- **Data approved:** the on-disk sources of plan §6 (WQP grab samples WY2008–21, USGS daily-value sites outside the
  FINAL split, sonde auxiliary labels, WQP logger rows), under data-hygiene rules 1–5 of plan §6, which are
  mandatory. **Oliver et al. 2024 (CC0):** approved as stream-extract-delete after a HEAD size check, inside M6's
  20 GB cap and the 60 GB floor; rows of protected groups are locked at extraction (counts only). HydroATLAS only if
  the zero-shot schema needs it (regional subsets). ERA5-Land through Open-Meteo: size the quota cost first and
  report it; at most 40 % of the shared daily budget while M1's forecast pull is running.
- **Tracks:**
  - **T-E** (EA England; zero-shot and fine-tuned): the primary SOTA opportunity. Reservation unchanged
    (`ea_england_allocation.md`). One common input schema for every model. The near-discharge stratum is defined from
    public metadata only. The amendment states, from the metadata group count, the minimum number of groups below
    which an endpoint is descriptive.
  - **T-H** (forcing-defined heatwave windows): approved as a claim endpoint inside T-E and T-B, in their Holm
    families as the plan proposes.
  - **T-B / N2 — joint look:** the v1 `M6/test_b` models and the arch-v2 claim model are frozen together and scored
    in **one** look after 2027-06-30. v1 models are secondary members. There is no earlier, separate v1 `test_b`
    freeze.
  - **T-D** (historical logger reaches): **secondary and descriptive only**, labelled "historical reconstruction".
    It cannot carry a §15.1 label: its groups are the spent Test-A groups and its years are training years. Its rows
    are locked at extraction and scored once with the frozen models.
  - T-M and T-K: deferred. Track R: unchanged; it carries no new claim.
- **Claim model and Holm families:** one claim model per track, chosen by a rule written in the amendment that uses
  inner-CV or validation data only, before the freeze. Each family is an intersection–union test over
  {R-TD, the better of G1/G2, P} with the every-seed rule. Other arms are secondary.
- **Selection criterion:** the change to 4 primary targets is approved for arch-v2 arms only and is disclosed. v1
  models stay as frozen.
- **Code:** only the unhashed paths listed in plan §8. The frozen code hash `5bd7d329…` must not change.
- **Amendment:** `docs/preregistration/hydromet_arch_v2_amendment.md`, drafted by M6 (plan step 0 said "the lead
  drafts"; rule 1 applies instead) and stamped by the lead. Before the stamp: plan steps 1–2 only.
- **Ruling 4b delivered (M3's EA use):** M3's H4 track uses EA sample-based data with its own partition file
  (`microbe_ea_ids.json`). M6 reserves Hydrology-API sonde data. There is no overlap, and each keeps its own split.

## Display names (2026-11-10, user instruction)

Main models are named SENTINEL-<one word>; the downstream set has its own family name. Canonical table:
`docs/NAMES.md`. Display names only: code identifiers, registry keys, paths and frozen files keep the old names.

## Lead rulings, afternoon of 2026-11-10 (section written 2026-11-10 13:26 EST)

Each ruling below was sent to the workstream before this section was written. No validation number on any new arm
existed when it was made. Stamps are recorded separately when they happen.

### Shared WQP label defect (found by M2, cause verified by the lead)

- **Cause.** `sentinel/data/matchups.py::load_wqp("processed")` reads every parquet under
  `processed/wqp_discrete` and recognises a result table by its columns. It therefore also reads
  `_qc_rejects.parquet` (24,647,135 rows removed by the WQP QC) and `_unmapped.parquet` (7,854,605 rows that could
  not be mapped) as ordinary results. It also never passes `depth_m` to `wqp_surface_samples`, so the
  "≤ 1 m or unknown" surface rule is not applied to processed tables.
- **One rule, project-wide (ruled for M2; intended for M7 after its counts):** labels come from the harmonised,
  QC-passed tables only (`wqp_discrete/variable=*/`); surface = `depth_m` ≤ 1.0 m or unknown; a result flagged
  "bottom" is dropped at any depth; Secchi is exempt as the function codes it. The unchanged
  `wqp_surface_samples` applies it, with `depth_m` passed as `result_depth`. A sample with no QC-passed surface
  result is dropped and the reason is recorded. The 395,900 ambiguous "Chlorophyll" rows stay out.
- **The shared module is not edited.** M2's reader is `sentinel/models/orbit/wqp_surface.py`.
- **M2.** Depth rule (option A) and sidecar exclusion approved. Before the dev_v5 build: change-log line in
  `orbit_protocol.md`, registry row with the side-table hash and counts (protected roles: counts only), data pin.
  No reported M2 number used a WQP label (dev_v1–v4 trainable tables held 0 WQP rows). The protected counts in
  `orbit_split_report_dev_v4.json` are superseded and recounted. If a test cell falls below a pre-registered floor
  the pre-registered consequence applies; the rule is not relaxed.
- **M7 exposure (metadata only).** The national NAIP matchup manifest lists both sidecar files under its sources.
  The 4-state snapshot (2026-10-24) lists `raw/wqp` and no sidecar, so the spent 4-state look is not exposed to
  the sidecar defect. P2 reads the harmonised FNU table only but is depth-blind. M7 was asked for counts by build ×
  target × role (row membership only on protected roles). **Holds until the lead rules on those counts:** the
  national-2b label build is not finalised, and the national-2 freeze candidate does not go to pre-test review.

### M5 BioAssess

- **M5-X scorer.** Approved: a dated change-log line in `bioassess_x_protocol.md` before any test data are seen;
  the scorer fits **every listed §6 comparator** at test; row 1 needs every paired lower bound > 0. bio.infer is
  included (it is §6 item 3, mandatory). GJAM and TRPI may be left out only on their pre-declared grounds, with the
  measured reason recorded. Then: tests, a new dev dry run, a regenerated freeze candidate, pre-test review.
- **M5-F choices (a)–(o).** Approved with these conditions: (a) coordinate-free context for the candidate, but the
  comparator list keeps the coordinate-using variants; (b) UK biological sample dates ≤ 2020-12-01; (e) DO
  coherence gets the standard-atmosphere altitude correction (uncorrected error ≈ 0.031 log10 near 600 m and 0.06
  near 1,150 m, the whole tolerance), constants unit-tested against the source, and the copy in
  `bioset_ma.py` is tested against the shared `hydromet/physics.py::do_sat_mgl`; (f) pool prevalence from taxa
  lists only, training rows only, offered to every context-taking comparator; (k) region context never supplies a
  locked, test or French label, and if prediction-time context uses unlabelled test-region inputs it is disclosed,
  identical for all models and reported with a no-region-context ablation; (n) plausibility ranges identical for
  every role and model; (o) resume points logged, the frozen checkpoint is hash-pinned.
- **Stamp:** after protocol v1 arrives with its hash. No French data and no validation number before it.

### M1 Sonde

- `sonde_arch_v2_deviations_part2.md` read in full by the lead (sha `408cf516…fb5ec`); no blocking issue. M1 adds
  the reference-window climatology as a dated conformance entry, reports the new hash, and the file then goes to
  independent review. A8 counts and A12 timings follow as append-only addendum lines. Part 1 and part 2 are stamped
  together. Step 1 waits for that stamp and for the full WY2008–2019 reforecast.

### M6 HydroMet levers

- **Snapshot.** Registry row `3deeb3b6bd27` (`M6-hydromet` / `hydromet_sota/prereg_snapshot`, 7 files, logged by
  the lead at 13:14 EST) holds the hashes of the lever protocol, pins, EA protocol draft and configs C1a–C2b. At
  that time the registry held 0 lever result rows.
- **Order of events (from file-write timestamps):** protocol 12:08 EST → configs 12:13 EST → first lever run folder
  12:20 EST. The protocol's header ("13:00 EST") and two "13:10 EST" lines state wrong clock times; M6 corrects
  them in place, appends a dated correction row, and logs a new snapshot row. A new snapshot row follows every
  later append, before the next lever result is scored.
- **EA England split:** no role draw is frozen. The lead rules on S after the independent review of the M6
  amendment. Until then no EA value is read for any statistic.

### M7 Lite

- `lite_arch_v2_amendment.md` v0.3 (sha `2b369018…8a56`) is frozen for review; further points go in a separate
  addendum draft.
- **Q12.** The confirmatory floor stays (≥ 100 chips in ≥ 40 water bodies; written before the index existed). The
  index has 189 chips in 38 water bodies, so **P2 is descriptive in this round**: one hardened look, no label. The
  floor is not lowered and no val or train water body moves into test. M7's label route this round is the national
  track under the frozen §8a rule. A larger P2 needs its own stamped addendum, designed from counts only.
- **To be written into the rulings file at the stamp:** a TabPFN v2 comparator through the shared loader
  (`sentinel.models.chemtox.tabpfn_model.load_tabpfn`; Q4's premise that it is not installed is wrong); conflict
  C2: the 308 teacher pairings on M2 Test-S site-dates carry no KD term or teacher-derived feature in any v2 arm or
  comparator, no M7 output is ever an input to anything scored on Test-S, and the 777 labelled chips stay in M7
  training.

### Independent pre-stamp reviews (running)

- Review 1: M2 `orbit_arch_v2_amendment.md`, M4 `chemtox_arch_v2_amendment.md`, M1 deviations part 1.
- Review 2: M3 `microbe_arch_v2_amendment.md`, M6 `hydromet_arch_v2_amendment.md`, M7 `lite_arch_v2_amendment.md`.
- Authors were told not to edit a file under review. A stamp follows only after the lead merges the review with
  the lead's own full read.

## Lead rulings and events, afternoon of 2026-11-10, part 2 (section written 2026-11-10 14:26 EST)

Appended only; nothing above this line was changed. No validation number on any new arm existed when these rulings
were made, and no amendment has been stamped since the M1 stamp (registry row `2921bb1ca000`, 12:23 EST).

### Stoppage and recovery

- Earlier this afternoon every agent and every review verifier stopped on a weekly usage-limit error. At 14:13–14:15
  EST three probe agents answered again. Agents started with default settings had been running on
  claude-opus-5-5. From now on every agent except M4 is started on the fable model by name; M4 runs on opus (the
  user's instruction).
- No file under review changed during the stoppage. Hashes re-checked at 14:14 and 14:21 EST: chemtox
  `b9326d49…`, orbit `5001373d…`, sonde deviations part 1 `031ddddc…`, part 2 `b17f3ec6…`, microbe
  `022841f3…`, hydromet `a65e6eb5…`, lite v0.3 `2b369018…`.
- The three review runs were resumed unchanged, so finished reviews were kept and only the missing verifiers
  (M2, M3, M6, M7) and the M1 part-2 review ran again.
- Reviews and verifier verdicts are kept verbatim in `docs/preregistration/reviews/arch_v2_20261110/` with an
  index (`README.md`). The workflow journals are the source.

### M4 SENTINEL-Toxin: stamp withheld, v2 ordered (sent 14:18 EST)

The verifier confirmed five blocking defects in `chemtox_arch_v2_amendment.md` (sha `b9326d49…`):

1. **Spent test rows in the new blocks.** Eight ADORE test partitions were already scored (28,265 ids). 26,808 of
   them are in the T1/T6 universe: 4,276 in T1_test (40.54 % of it) and 22,532 in the training pool (37.72 %).
   Only 6,272 T1_test rows (536 chemicals, 364 clusters) are unseen. This breaks campaign rule 1.
2. **Power figures too optimistic.** The minimum detectable effects were computed as if rows were independent. At
   the level of the hold-out unit they are 0.0474 / 0.0268 / 0.0532 (T1 / T6a / T6b), 2.5 to 5 times larger.
3. Label statistics of sealed rows were printed during the split build.
4. Auxiliary-task rows could carry test chemicals into training.
5. The split builder and a labelled intermediate lived in a temporary directory with no pinned provenance.

Rulings L1–L11 (binding for v2; they go into `chemtox_arch_v2_lead_rulings.md` at the stamp):

- **L1.** Spent ADORE test rows leave the T1/T6 universe entirely: no test block, no training pool, no auxiliary,
  multitask, pretraining or ablation set. Spent partitions are derived by code from `results/registry.jsonl`,
  with counted assertions; the id list is frozen with its sha256. A reserved-but-unscored ADORE test partition is
  reported (counts only) and not subtracted without a lead ruling.
- **L2.** Hold-out unit = connected component over (t1_cluster, parent_key family). It is also the bootstrap and
  MDE resampling unit.
- **L3.** The split is re-derived with the same label-blind procedure (same clustering, cut-off, seed, draw rule).
  New artefacts are named `…_v2`. The sealed v1 split and v1 cluster file are not touched. The v1 text is kept
  byte for byte as `chemtox_arch_v2_amendment_v1_unstamped.md`; the v2 header says v1 was reviewed and not
  stamped.
- **L4.** From counts only, M4 tabulates the unit-level MDE at intraclass correlation 0.5 and 1.0 for T1 test
  shares of 15, 20, 25 and 30 % (and the T6a/T6b unit counts) and proposes one share with a written reason. The
  lead rules at the stamp. A block that cannot detect a realistic gain carries no §15.1 label (descriptive only).
- **L5.** `unseen_taxa.py` and `unseen_taxa_guard.py` are not edited. A new power-helper module with tests
  (it reproduces the closed-form unit-level value at icc = 1 and the row-level value at icc = 0).
- **L6.** No label-derived quantity of any v2 sealed block before its FREEZE. The v1 read is recorded as a
  disclosed deviation.
- **L7.** The auxiliary-leak and pretrained-cache verdicts as ruled by the verifier, extended by L1 and L2;
  filtered auxiliary counts are given in the amendment.
- **L8.** Path, size and sha256 of the labelled scratch intermediate are recorded, then it is deleted. No pinned
  artefact lives in a temporary directory.
- **L9.** The claim that the gpboost reference is frozen is struck. `sentinel/models/chemtox/gpboost_model.py`
  is not edited. The Bio-QSARs citation is corrected.
- **L10.** The T1/T6 guard module, pins, experiment key and protected-labels artefact are built as code now and
  reviewed before any look.
- **L11.** The lead adds the v2 blocks to `sota_campaign.md` at the stamp (file name, sha256, counts).

Every other verifier verdict (27 in all, `M4_verify.json`) and every "missed" item is implemented as its ruling
text says. M4 reports the v2 sha256, a table "verdict → where addressed", the L1 counts and the L4 table. A delta
review follows, then the stamp. No validation fit meanwhile.

### M1 SENTINEL-Sonde

- Part 2 v0.2: sha `b17f3ec6…63f4`, 229 lines, verified by the lead at 13:26 EST, body closed for review
  (integrity/parity and code-vs-text lenses, then a verifier).
- GBM references: the timing run was stopped in favour of the reforecast extraction, which is on the critical
  path. Measured lower bound: one horizon at the 1.5 M row cap with 7 boosters and 6 threads takes more than 45
  minutes. M1 proposes a declared budget from timing arithmetic only; no validation number is used to choose it;
  one rule for GBM-NWP and PF-GBM; it must not handicap the references; it is stamped as an addendum line before
  any CV run.
- The part-1 review (`M1dev_review.json`) has four blocking findings: D2 (the 19-level quantile reference must
  stay a mandatory configuration and the step-1 comparator), U1 (the GFS product never reaches SONDE-HF or R-NH in
  CV because of a standardisation defect), U3 (the reference-window climatology needs the issue-window row rule
  for every model), U8 (the file must match a frozen code state, with hashes). That run had no verifier, so the
  lead checks each finding and sends one consolidated instruction when the part-2 review is back. Step 1 does not
  start before the stamp.

### M6 SENTINEL-Hydro levers

- Snapshot row `09d19d653747` (by the lever engineer, after the clock-time corrections) supersedes
  `3deeb3b6bd27`. C2a seed 0 was scored after it: rows `cc4ae2da6f60` (inner_primary_mse 0.117455) and
  `9772f206ad93` (inner_mse_7targets 0.216031). The reference ealstm_ws has mean 0.11786 (SD 0.0064): no
  visible gain. C2a gets no tuning beyond the pre-declared lever list.
- C1a and C1b (seed 0) started after the upstream forcing table was built (13:46 EST); C2b is queued.
- EA England split: still on hold.
- Architecture engineer: R-TD grab share is ruled at the stamp; K600 is imported from an existing implementation,
  not written a third time, and the shared location is fixed at the stamp; `processed/hydromet_sota_v2/` is
  accepted with pinned manifests.

### Repo-wide reserved-site guard fails for four new files (found by the lead at 14:23 EST)

`tests/test_reserved_loaders.py::test_no_unguarded_reader_of_the_shared_tiers` fails for
`scripts/data/sota_hydromet_v2_build.py`, `sentinel/hydromet_sota/gso_mt/runner.py` (M6) and
`sentinel/models/litev2/p2.py`, `sentinel/models/litev2/p2_index.py` (M7). M6 and M7 fix their files with the
shared helper (no allowlist entry) and report, counts only, how many of the 729 reserved new sites are in anything
already built. If any is, they stop and the lead rules before a rebuild.

### M2 SENTINEL-Orbit: stray ABORTED marker

- `sentinel_runs/orbit/test_looks/M2_test/ABORTED.json` (0444, 88 bytes, 2026-11-09 17:26:57 EST, sha
  `efa31da5…5a32`) is a test artefact, not a look. Evidence: its reason string is the literal used at
  `tests/test_orbit_testlook.py:201`, and lines 196–197 of that test undo the sandbox and then point the runs
  root at the real one; no `FREEZE_orbit.json` exists; the look folder holds no other file; the registry
  (73,065 rows at 14:25 EST) has no M2 claim, seal, abort or test-score row (the only M2 rows with "test" in the
  split are counts-only design rows).
- M2 fixes the test so it cannot write under the real runs root. The lead removes the marker after that fix and
  records the removal here.

### M7 SENTINEL-Lite

Both reviews of v0.3 have two blocking findings each (stale statements of fact; TabPFN declared unavailable; no
WQP label rule). The verifier is running; a v0.4 instruction follows it. Meanwhile M7 delivers the counts owed
(WQP exposure by build × target × role; Test-S overlap by keys) and prepares the label reader by importing M2's
`sentinel/models/orbit/wqp_surface.py`. The holds on national-2b and on the national-2 freeze candidate stay.

### Downstream

- **D4 (AEGIS-Tap).** The validation dry run was not byte-identical between runs (threaded forest prediction,
  differences ≤ 2.7e-15 in 8 forest-derived columns; every AUROC bit-identical). Ruling: forest prediction is made
  single-threaded, two dry runs must be byte-identical, every validation AUROC must be unchanged bit for bit, a
  new candidate is generated, and an independent delta review precedes the FREEZE and the single look.
- **D7.** MSST (mean summer stream temperature) is approved as an added comparator, score only; MAST stays with
  its corrected description (mean annual); the family is six and the candidate must beat every listed comparator.
  No freeze candidate yet. A counts-only design note for a pre-registered ecoregion-transfer track is written
  first; both tracks are frozen together with one look event; the validation numbers already seen are disclosed
  in it as prior knowledge.
- **Five completed apps.** Their FREEZE-hashed pins hold a HEAD-dependent `pip_freeze_sha256`, so a
  rescore-from-saved is refused after any commit. The pins are not edited; this is recorded as a known limitation.
- **Commit hold.** D4's environment pin no longer depends on git HEAD (`pip freeze --exclude-editable`), so the
  hold can be lifted. The lead makes the commit after inspecting the untracked files.

## Lead rulings and events, afternoon of 2026-11-10, part 3 (section written 2026-11-10 14:33 EST)

### M5 SENTINEL-Biota

- **M5-F protocol v1 received.** `docs/preregistration/bioassess_f_protocol.md`, sha256
  `480c765fb3f783b2d441f6aaeec6e6d263d42b9ccf15b2515fe23f9ef1ef099e` (85,198 bytes, 960 lines, mode 0664), hash
  checked by the lead at 14:26 and 14:30 EST. Fetch log `bioassess_f_doc_fetch_log.md` sha256
  `d120879477767b175ae4b1b78197cc3fb40cc89e3cfe7d48e0352bfee1881df8`. An independent delta review (two lenses and a
  verifier, workflow run `wf_4e69f9a1-3b0`) was started at 14:31 EST on that exact hash. M5 was told not to edit
  either file during the review. No stamp yet. No French data may be downloaded or read, and no validation number
  produced on any M5-F arm, before the stamp.
- **M5-X, GJAM comparator: "not compared, with reason".** M5 reported that GJAM failed the fidelity check on fold 0
  of both blocks (fidelity_pass FALSE) and that the measured fits took 99.3 min (X-L) and 114 min (X-U). The lead
  read `bioassess_x_protocol.md` §6 comparator 4 (lines 126–132), amendment v4.8 item 8 (lines 335–342) and the v6
  entry of 2026-11-09 (lines 371–382): the fidelity criterion (r ≥ 0.90, else "not compared, with reason") was fixed
  before any GJAM development prediction was scored. **Ruling:** the scorer lists GJAM as "not compared, with
  reason: failed the pre-declared fidelity check (v4.8 item 8 as corrected in v6)". Conditions: (a) the 2-CPU-hour
  ground of line 132 is **not** the ground used, and the fit times are recorded; (b) per block and target, both
  correlations, the row count and the path and sha256 of the fidelity files go in the scorer output and the freeze
  candidate; (c) the older "only if it cannot run within 2 CPU-hours" sentence is not edited if frozen; a dated
  change-log entry or a candidate disclosure states that item 8 / v6 add the fidelity ground, and the exclusion is
  disclosed as a limitation; (d) no GJAM prediction is scored on test rows and the check is not re-run after
  tuning; (e) no claim wording of the form "beats all joint-species models".
- **M5-X dev dry run.** Exited 0 at 14:16 EST (run folder `sentinel_runs/bioassess/x_final_dryrun_dev_20261110T115830`).
  The candidate will be regenerated after the approved scorer change; the pre-test review runs on the new hash.

### M1 SENTINEL-Sonde: review of deviations part 2 (integrity lens returned 14:31 EST)

- Reviewed file: `sonde_arch_v2_deviations_part2.md`, sha256 `b17f3ec6…63f4` (hash matched). **Verdict: REVISE.**
  Four blocking findings: P2-01 (gage height dropped on a false statement: `gage_ft_mean` is indexed at 1,258
  sites), P2-02 (GBM-NWP and PF-GBM fit only rows to 2019-09-30 while the networks train to 2021-09-30; recorded in
  neither part), P2-03 (the full-rows GBM configuration of A12 is not in the drivers, and the 2-hour fallback rule
  is not checkable), P2-04 (reference-window climatology has no "issue ≥ reference end + 42 d" row rule; the same
  defect as U3 of the part-1 review, confirmed by the lead in `prep.py`). Should-fix: P2-05 (GFS slot never reaches
  the networks; the same defect as U1, confirmed by the lead in `data_v2.py` and `sonde_v2_cv.py`), P2-06 to P2-12.
  Notes: P2-13, P2-14. The code lens and the verifier are still running.
- **Consequence.** No M1 new-architecture number can be produced yet: step 1 and CV wait for the code fixes, one
  consolidated deviations file, a code freeze with a sha256 list, a delta review and the lead stamp.

## Lead rulings and events, afternoon of 2026-11-10, part 4 (section written 2026-11-10 14:46 EST)

### M3 SENTINEL-Microbe: architecture amendment stamped (partial release)

- **Stamp.** Registry row `421854a9d225` (`M3-microbe` / `microbe/prereg_snapshot`), written by the lead at
  2026-11-10T19:41:37+00:00 (14:41:37 EST). `docs/preregistration/microbe_arch_v2_amendment.md` sha256
  `022841f3e94498efd94b4258449730472f790c5c2ef800556350cfe55d82eb6a` (845 lines, 61,069 bytes), stamped as written,
  mode 0444. `docs/preregistration/microbe_arch_v2_lead_rulings.md` sha256
  `e148a09def685f6fa730650e24ba384389daa1fe44d29c07151568da028ecd95`, mode 0444. The row pins 12 files (amendment,
  rulings, this file as it stood at the stamp with sha256 `611c55cf…9e12` and 453 lines, the M3 plan, the three M3
  protocols, the two split files and the three review files). The guard `sentinel/models/microbe/stamp.py`
  returned stamped = True after the row was written. The git commit is deferred (commit hold) and is owed before
  any M3 freeze.
- **Time in the rulings header.** The rulings file header says "19:45 UTC (14:45 EST)". The file was written a few
  minutes before the row. The binding stamp time is the registry row timestamp, 19:41:37 UTC. The file is 0444 and
  hashed in the row, so it is not edited.
- **Basis.** Two independent reviews and an adversarial verifier on the exact hash (workflow run
  `wf_5a96bec9-d7b`; files `M3_review_integrity.json`, `M3_review_design.json`, `M3_verify.json` in
  `docs/preregistration/reviews/arch_v2_20261110/`); verifier recommendation: stamp with rulings. Before the stamp
  the lead re-read the amendment in full, reproduced the header and Appendix B hashes, and confirmed that the
  registry held no M3 new-arm row and that no EA or dissolved-gas label file was on disk.
- **Scope: partial.** Released on the `lodo` track: D1 NicheInvert-S (slot #6) with ablations A0 and A1,
  `xgb_nichez_context` and the calibration diagnostic; `xgb_v4mr` (slot #7) with its twins; the parity list; the
  GEO development runs G1, G3, G7, G8, G9; D4 after its label-free confound check. **Not released:** D2
  NicheGeo-Phys, the added EA target family, H4, every EA label download, and the dissolved-gas (GAS-3) download
  and fits. Each needs a new deviations file (`microbe_arch_v2_deviations_NN.md`), reviewed and stamped by the lead.
- **Main rulings.** The cap of 8 configurations stays (slot #5 retired; #6 to #8 on `lodo` only; G2, G4, G6
  dropped). The table models `xgb_v4mr` and `xgb_v4mr_stack` cannot be M* for H-M3. Every listed comparator must be
  beaten at the sealed look. The D1 gate is evaluated once by the lead from registry rows. Designs B and C for the
  EA data are rejected. The dissolved-gas download is run by the lead and waits for the project owner's go-ahead on
  token use. The freeze candidate is due no later than 2026-11-30.
- **M3 told at 14:42 EST** (one message): step 0 (guard wiring, loader hardening, owed tests) first, then step 1.
  M3 reports the moment the first D1 development run is running.

### M2 SENTINEL-Orbit: label-rule records received (14:43 EST)

- M2 reported the records for conditions A to F of the one WQP label rule: side table
  `processed/orbit_wqp_surface/surface_samples.parquet` sha256 `8ed6a309…3a31`; registry summary row
  `242aa40e1913` (`orbit_wqp_depth_rule`); count files `orbit_wqp_depth_rule_counts_20261110.json` and
  `orbit_wqp_rule_cellcounts_20261110.json`. No pre-registered floor is crossed on the counts reported. The
  amendment is untouched (sha256 `5001373d…df8a`). `testlook.py` changed (data pins), so the v1 freeze candidate is
  stale until it is regenerated. dev_v5 is not built (waits for the 2015–2023 chip build).
- The test that wrote the stray `ABORTED.json` is fixed (temporary runs root, guarded writer). Removal of the
  marker is the lead's step and is recorded separately when done.

## part 5 (section written 2026-11-10 14:55 EST)

### M6 SENTINEL-Hydro: architecture-v2 amendment stamped (partial)

- Registry row `b37a0319964c` (`M6-hydromet` / `hydromet_arch_v2/prereg_snapshot`), timestamp 2026-11-10T19:52:24+00:00 (binding time).
- `docs/preregistration/hydromet_arch_v2_amendment.md` sha256 `a65e6eb578f5bebe001dada100cd8ea49f2383b80987cd3927014f759696e656` (448 lines, as reviewed), 0444.
- `docs/preregistration/hydromet_arch_v2_lead_rulings.md` sha256 `b144974a96c2140c933ccbe1e8d3247d9a1ffa0ad6663ee958237e33eb4179b0` (225 lines), 0444. It wins where the two differ.
- Review: `M6_review_integrity.json`, `M6_review_design.json`, `M6_verify.json` (run `wf_5a96bec9-d7b`), verifier recommendation stamp_with_rulings; hashes in the stamp row.
- Counts at the stamp (in the row): no `M6V2`, `M6EA`, `M6/test_b` registry rows; 2 lever rows `M6SOTA/inner_v1`; `configs_tried.jsonl` 102 rows, 4 arch-v2 rows, all `smoke: true`. `stamp_status()` returned stamped True.
- Scope: the stamp alone releases **no fit**. First post-stamp fit needs deviations entry 1 (new file `hydromet_arch_v2_deviations.md`: constants module with sources and tests, `pins.json`, licence rows, T-B/N2 G and G_eff, joint-look deviation, lever declaration) and the extended code guard (L10), stamped by the lead. Not released: track T-E (England; by reference, on hold), D2 grid and DO stage, Powell rows, Tier 2, any look.
- Main rulings: statics 191 (188 + 3 VAA; "194" was a slip), dynamic 30; G1 gets the §3 additions (stronger baseline), G2 = G1 + Te features + DO saturation + stacked predictions; one G-D1a gate on J_sonde; Tier 1 only; closed variant list for the cap of 12; R-TD one transcribed configuration, fitted in both label sets; comparator set {R-TD with grab, R-TD published form, G1, G2, P} (+ references-only stack for D3); added necessary condition against co-scored v1 and lever models; T-E split S = 0.50, all 1,964 stations get a status, writer run once by the lead; pre-stamp hourly-build incident recorded.
- Told at 14:53 EST: the M6 architecture engineer (stamp, answers, order of work, question on the 14:51 `g1.p1` smoke row) and the M6 lever engineer (upstream-forcing table statement, lever protocol §8 alignment, EA split fixes, lever inner-row declaration).
- Open for the lead: commission the dated novelty search for the diel observation operator; shared Powell role table (X3).

## part 6 (section written 2026-11-11 13:14 EST, covering 2026-11-10 evening to 2026-11-11 midday)

(The header of this section first read "13:20 EST"; the lead wrote that figure from memory instead of from
the clock, and corrected it to the true write time, 13:14 EST, on 2026-11-12. No registry row or frozen file
cites the wrong figure.)

### The usage-limit stop

Every background workstream agent was killed by a model usage limit at about 2026-11-10 21:00 EST and none ran
again until about 2026-11-11 12:55 EST. The processes they had already launched kept running throughout, so the
reference fits, comparator sweeps and downloads continued unattended; nothing was lost and no agent decision was
made in that window. All eight workstream agents were resumed from their own transcripts on 2026-11-11.

Hardware changed in the same window: another user took 7 of the 10 GPUs (indices 2, 3, 4, 6, 7, 8, 9). Only 0, 1
and 5 were free at 12:45 EST on 2026-11-11; load was 29 of 48 cores and 170 GB were free on `/`. GPU 2 and every
other GPU carrying another user's process are never touched.

### M1 SENTINEL-Sonde: GBM ruling

- `docs/preregistration/sonde_arch_v2_gbm_lead_ruling_20261110.md`, sha256
  `3028fc1bd0509152e7428ad8a0ccbe27dece086027da9713bc9dae20bbf32c5b`, 0444; registry row `6cad67b32813`
  (`M1-sonde` / `sonde/lead_gbm_ruling`, 2026-11-10 20:40 EST). Rulings G-1 to G-9: full rows, frozen recipe,
  LightGBM GPU for every GBM fit of both arms, booster-level resume, no repeat of the timing benchmark. Not a
  stamp; it releases no driver. M1's deviations-v2 package, its delta review and its stamp are still owed.

### M3 SENTINEL-Biota: the V4-MR compute ruling

- `docs/preregistration/microbe_arch_v2_v4mr_lead_ruling_20261110.md`, sha256
  `1a65d47ad65398827ad64d8e784d7a819c556ec17e65c8fa6d50d9a95625469e`, 0444; registry row `fa48ff4c72bf`
  (`M3-microbe` / `microbe/lead_v4mr_ruling`, 2026-11-11T01:56:19+00:00). Rulings V-1 to V-10: `xgb_v4mr` runs on
  `lodo` exactly as amendment §3.1; the D3a CPU figure of 6 CPU-h per track is replaced on `lodo` by at most 30
  CPU-h per target family and 60 in all (projection 21.18 per family); one family at a time, P first; the runner
  edit is `CPU_BUDGET_H["xgb_v4mr"] 6.0 -> 30.0` and nothing else; the code state is frozen from the first shard
  to the G merge; the 12-thread capacity is **not** raised; family-G tables do not hold the D1 gate; D3b is not
  ruled and needs its own figure. Deviations recorded in it: Dev-a (the D3a CPU figure) and Dev-b (parallel CPU
  jobs against amendment §12 row 21 and rule 5 above).
- 544 `microbe_arch_v2_cv` rows were registered while no agent ran (WA-tol, WA-PLS, NicheInvert-S,
  NicheInvert-S[A0], TabPFNv2[V4-CLR], TabPFNv2[genus-CLR], RF[V4-CLR], V4-XGB[cap 3,000]). No `xgb_v4mr` row
  exists yet. Nobody states a D1 gate outcome before the lead's single evaluation (B6).

### M6 SENTINEL-Hydro: the code-pin record and the batch confirmation (entry-1 §3 step 4)

This subsection is the record that entry-1 lead rulings §3 step 4 requires of the lead.

- **Stamp rows of this round, in full:** `b37a0319964c` (the amendment stamp of 2026-11-10T19:52:24+00:00) and
  **`e956ed69fd42`** (`M6-hydromet` / `hydromet_arch_v2/prereg_snapshot`, 2026-11-11T01:01:16+00:00), which is the
  row that released the reference fits. Every arch-v2 run record and registry row of this round cites
  `e956ed69fd42`. Part 5 above listed only `b37a0319964c`; that omission is corrected here.
- **Code-pin record:** `docs/preregistration/hydromet_arch_v2_code_pins.json`, sha256
  **`574307a10dd417c03997890bf4022f6ac346be01de6e2a906acbfc1e350c0182`**, 0444, 18 files, written by the
  architecture engineer; its registry row is **`7744d6502add`** (`M6V2/pins_v1`, model `code_pins`,
  2026-11-11T01:40:13+00:00, value 18). The lead re-hashed all 18 files on 2026-11-10 at 20:57 EST: all 18 match.
  `assert_released()` at the same time returned stamped True, amendment sha256 `a65e6eb5…e656`, pins sha256
  `84958df5…c5d9`, 38 pinned files, `changed_under_stamp {}`, code pins `574307a1…0182`, 18 code-pinned files,
  `code_changed_under_stamp {}`.
- **The batch check.** An independent reviewer that did not write the code checked the batch against entry-1 §2.
  Verdict `confirm_with_lead_rulings`, no blocker. It verified every §2 item with file:line evidence and a unit
  test; that the batch changed exactly the 8 code and 3 test files the engineer listed and nothing else since
  `e956ed69fd42`; that all five entry points call `assert_released` before any row read and that only `--smoke`
  bypasses it, with the one F7-sanctioned exception `--smoke --d2-kill-rule` (row `afc1fbaebe0d`); that all 15
  non-smoke run directories and all 38 M6V2 rows carry the release block; 134 tests passed, 0 failed, 0 skipped;
  34 of 34 mutations killed. **The 36 `M6V2/inner_v1` reference-fit rows are not void.**
- **Confirmation.** On that basis the lead confirms the batch of entry-1 §3 step 1. The D1 grid, selection, gate
  G-D1a and the stacks are released, under the rulings written in
  `docs/preregistration/hydromet_arch_v2_batch_confirmation_20261111.md` (see below).

### M6 SENTINEL-Hydro: the reference fits and the CPU ruling

- 36 rows under `M6V2/inner_v1`: R-TD and R-TD-W in both label forms for seeds 0-2 (12 GPU fits) and G1 and G2
  seed 0 with their selections. Launch logs: `rtd` queue finished 2026-11-10 22:25 EST, `rtdw_published` 22:57,
  `rtdw_fixed` 2026-11-11 00:15, `g1_sel_s0` 02:26, `g2_sel_s0` 05:55. No run failed and none is missing from the
  registry. No validation, test or England number exists.
- `docs/preregistration/hydromet_arch_v2_cpu_lead_ruling_20261111.md`, sha256
  `0d21f6dfe13107e7b12df428648c7c0d5e14d620c3854ff9fe2bf5a810b37051`, 0444; registry row **`a15c846c1d5f`**
  (`M6-hydromet` / `hydromet_arch_v2/lead_cpu_ruling`, 2026-11-11T18:06:10+00:00). **C-1** is a reading, not a
  deviation: "≤ 2 h per process" in amendment §12 sits inside that bullet's GPU clause, and the CPU clause sets
  only "one heavy job at a time, ≤ 6 threads", so the physics chain's 3.5-hour CPU processes exceed no stamped
  limit. This corrects a lead message of the same day that had called it a deviation. **C-2** authorises a second
  concurrent CPU job of this workstream as a deviation from "CPU: one heavy job at a time", capped at two jobs of
  6 threads each under a load guard of 48, logged, released work only. **C-3** leaves the GPU rules, the disk
  floor and the D1 release gate untouched; the ruling expires with the round and extends to no other workstream.

### M7 SENTINEL-Lite: architecture-v2 stamp, 2026-11-11 13:02 EST

- Registry row **`5879088974eb`** (`M7-lite` / `lite/prereg_snapshot`, 2026-11-11T18:02:38+00:00, `written_by`
  lead, value 4). `python -m sentinel.models.litev2.stamp` returns `"stamped": true`. A v2 run whose log cites
  another `lite/prereg_snapshot` row id is void (ruling N-03).
- Stamped byte for byte: `lite_arch_v2_amendment.md` `2b369018…8a56` (DRAFT v0.3),
  `lite_arch_v2_label_addendum.md` `bcbd86de…9049`, `lite_arch_v2_deviations.md` `23e6fd87…642c`, and the lead
  rulings file `docs/preregistration/lite_arch_v2_lead_rulings.md`
  `95d5bdcbd0b2dba757fe79ab6b70be8d06fd38047db62acd91744b41be5d9c29` (929 lines), which wins where they differ.
  All four are 0444, as are `lite_split_national2b.json`, `lite_protocol.md`, `lite_national_protocol.md`,
  `labels_national2b.parquet` and the P2 index from the stamp.
- Lead's own pre-stamp checks: all 39 files of the code record `563894b9…afe1` re-hashed and matching; the eleven
  `tests/test_litev2*.py` files run by the lead gave 120 passed, 0 failed, 0 skipped;
  `tests/test_lite.py::test_scoring_hash_covers_scorer_import_closure` still fails at `tests/test_lite.py:496`
  and stays failing as the record of deviation 10; zero rows under each of the five v2 experiments.
- Review: `docs/preregistration/reviews/arch_v2_20261110/M7v2_stamp_review.{json,md}`, verdict
  `stamp_with_lead_rulings`. The rulings file carries R-01 to R-09, N-01 to N-06, the five open points of entry
  11, all 45 verifier items, rulings D-0 to D-5, the pins, the deviation-10 correction and seven lead orders
  reproduced verbatim as annexes.
- **D-0**: selection rule S is the 3-seed ensemble mean, verified by the lead in
  `scripts/train/lite_train.py:112,116,123,124-127`, `scripts/eval/lite_select.py:50-52` and the 32
  `lite_val_national2` rows; the carrier of any label stays the INT8 pipeline of seed 0.
- First v2 fit: `rerun_crop256_kd03_national2b` on GPU 0, PID 2668410, 2026-11-11 13:06:46 EST; the TabPFN memory
  test registered a cap of 10,000 rows (row `ad650fe62de2`) before it. M7 is allocated at most two GPUs.

### M2 SENTINEL-Orbit

- 1,762 `orbit_val_dev_v5` rows and 72 rows each under `orbit_power_dev_v5` and `orbit_power_dev_v5_trackU` were
  registered while no agent ran; the track-U baselines are still running. No v2 arm or comparator has been fitted.
- The independent leakage review of `orbit_v2/targets.py`, `context.py`, `devm.py` and
  `scripts/data/orbitv2_build_dev_v5m.py` returned `pass_with_lead_rulings`, no blocking finding, and **no dev_v5
  row is voided**; the six reviewed files hashed equal at the start and the end of the review. Three findings need
  lead rulings before the value-reading dev_v5m build: L-01 (no code gate ties `--mode build` to the R-21
  review), L-03 (whether the `context.py` chip-id pin is a dev_v5m artefact under R-21) and L-04 (the real-cache
  R-21 test skips until built and then neither recomputes the protected key sets nor calls `audit_artefacts`).
- Reading (b) answered: the registry holds **no** v1 selection row, so no member fit may start yet. M2 registers
  one dedicated row after the selection is final, under workstream `M2-orbit` exactly, experiment
  `orbit_arch_v2/v1_selection`, carrying the §6 rule text, the candidate sha256 and `fit_scheme = "base"`, and
  names its id to the lead before the first member fit. A dry-run row is not a selection row.
- Headline caution on the record: the best v1 arm leads the strongest published comparator by 3.9 MdSA points on
  chl-a (48.56 against 52.49) with seeds spreading 48.14 to 53.27. That is not a §15.1 claim and no write-up may
  call it one before the paired block-bootstrap interval excludes zero in at least three seeds.

### D4 AEGIS-Tap: the FREEZE file

- `docs/preregistration/FREEZE_downstream_taprisk.json` written by the lead 2026-11-11 13:11 EST, sha256
  `c8e18904cfd1a7f7cd110e1c2c0b83089c6bb34f6c0bcdae0145c39d2915241c`, 0444;
  `taprisk_look.load_freeze()` accepts it. It pins the candidate record `2bff8c92…8a1d`, the split
  `a4a1fc7b…3298`, `scoring_code_sha256` `1623ccbd…f0c3`, `registry_scoring_code_sha256` `f63ed306…3e99`, the
  24 data pins `55bb6ddf…c45b`, both path roots and the environment pin `19a9cedf…4c67`, each recomputed by the
  lead and equal to the candidate. It authorises **one** look and nothing else; a rescore, a repair or any
  further test read needs a new lead freeze file.
- **The look has not been run and is not released yet.** The stamp procedure above says "The commit and a public
  push must exist before any freeze on the tracks concerned", and the campaign never claims OSF registration — it
  claims that the plan was frozen in a public GitHub commit before testing. The local commit and the public push
  therefore come first, and the push needs a fresh GitHub token from the user, since the tokens pasted earlier
  are to be treated as compromised and revoked. The look runs only after that.

### Lead items still open at 2026-11-11 13:20 EST

M6: rulings on entry 2 (draft `22f463e8…8f27`, under independent review) and on R1 of the batch check. M4: the
pins file, the G-7 chmods, the `chemtox/prereg_snapshot` row and the ruling on the five flagged items, all of
which wait on the guard delta re-review. M2: readings (a) to (i) in a lead file, and L-01, L-03, L-04. M1: the
delta review and the stamp. M5: the X delta review and `bioassess_x_freeze.json`. Lever: the joint-look ruling
and the England T-E entry with its four open items. D4: the commit, the push, then the single look, which also
lifts the commit hold. D7: the four decisions of the design note.

## part 7 (section written 2026-11-12 01:08 EST)

(The header first claimed 01:09 EST and that the time had been read from the clock immediately before
writing. The clock read 01:08:44 when the section was appended, so the figure was a minute ahead and the
claim was not true of the figure: the text had been composed before the clock was read. Corrected the same
minute. This is the third instance of the same slip in two days and the reason the lesson at the end of this
part is written as a procedure rather than a reminder.)

### D4 AEGIS-Tap: the plan is public and the single look has been run

- Commit **`0dfd3d2`** on branch `v2-rebuild`, pushed to `https://github.com/austinjin1/SENTINEL-STOCKHOLM.git` at
  about 2026-11-12 00:50 EST: 539 files, 141 of them under `docs/preregistration/`. This is the commit that makes
  the architecture-v2 stamps and the D4 freeze **public before testing**, which is the claim the campaign makes
  (never "registered on OSF"). The user supplied a fresh GitHub token for the push; it was used once, never
  written to disk or into the git remote, and the lead verified afterwards that no credential persisted in the
  git configuration. The user was told to treat that token as spent and revoke it.
- Five stray files were deliberately left out of the commit: `uni_keys.pkl` (9.5 MB pickled DataFrame at the repo
  root, referenced by nothing in the tree) and four 5.5 MB `*.data` blobs with UUID names. They are untracked and
  were reported to the user rather than swept into the record.
- `docs/preregistration/FREEZE_downstream_taprisk.json`, sha256
  `c8e18904cfd1a7f7cd110e1c2c0b83089c6bb34f6c0bcdae0145c39d2915241c`, 0444.
- The single look was started at 2026-11-12 00:56:02 EST, after the lead confirmed the freeze file was inside the
  pushed commit. Its marker `TEST_LOOK.json` records the freeze sha256, the pid and the host, so it cannot be
  claimed twice. The commit hold lifts with this look.

### SENTINEL-Hydro: the joint validation step is ruled but NOT released

- `docs/preregistration/hydromet_joint_val_lead_ruling_20261112.md`, sha256
  `5dd453a5bcf85fbd9f91d812cb109b3ff7128ab608b9d314e6bacd688419123c`, 0444; registry row **`1d0ecb11990f`**
  (`hydromet_sota/lead_joint_val_ruling`, 2026-11-12T06:03:07+00:00, `releases_step` false).
- It rules on the lever engineer's procedure document (sha256 `ee328554…0357`, cited in the row, left unedited).
  One invocation over the lever **and** arch-v2 prediction sets together, because a cell enters only if it is
  finite for every model in the look, so the row set is a function of the model set and separate runs cannot be
  compared afterwards. A lever-only run is not authorised now or later. Every number is descriptive (the cell was
  selected on in six earlier cycles). The input set of each model is a required table column and a required
  sentence in any write-up. Track N is excluded and keeps its own hold. `HOLD_VAL_SCORING` stays until a separate
  dated lead message, which comes after the arch-v2 validation step is released.
- The lever scorer currently cannot take a lead-written model set and has no input-set column; the engineer was
  told to prepare that declared change to `scripts/eval/sota_hydromet_score.py` before the release, driven by a
  lead-written 0444 JSON model-set file, with the scorer refusing any directory that file does not name.
- EA forcing pull: stalled on its own 40 % 24-hour API cap at 300 of 2,416 requests; about a week to finish. The
  cap is **not** raised — it is our own politeness limit on a public API. The forcings, not the lead's stamped
  entry, are therefore the critical path for track T-E, and the delay is not a hold on the science.

### SENTINEL-Hydro: D1 complete, gate G-D1a FAILED, entry-2 rulings written

- D1: 14 runs, all registered under the one code state — grid g1-g3 seed 0, g1 seeds 1-2, `abl_nograb` seeds 0-2,
  `abl_indep` seeds 0-2 and the claim-form refits. Selection written once: point **g1**, row `ac5c0fb24f78`.
- **Gate G-D1a: failed.** Relative reduction of the 3-seed mean J_sonde, selected D1 against ablation (a), was
  **0.0205** against the pre-registered threshold of 0.03. Evaluated once, before any other model's variant, row
  **`29ec9b38f6f1`**. Consequence under amendment §8: every model's claim configuration is its **no-grab**
  variant (D1 → `abl_nograb`, R-TD and R-TD-W → published, G1/G2 → nograb, P unchanged; stack label form
  nograb). The grab-form runs keep their rows and their place in every table. The threshold is not re-read now
  that the number is known.
- The physics arm P finished 2026-11-11 20:57:51 EST after 4 processes, about 15 h of wall clock and about 56
  core-hours; its figures go into entry 3 under ruling C-1.
- `docs/preregistration/hydromet_arch_v2_entry2_lead_rulings.md`, sha256
  `1d4fe733b5be990739f6d196eb303dd6e7a432dd30e6d11a3eab90f2578aff12`, 0444; registry row **`129fa226305d`**
  (`hydromet_arch_v2/lead_entry2_rulings`, 2026-11-12T06:07:35+00:00). Rulings E-1 to E-6 after an independent
  review of the entry-2 draft (verdict `append_with_lead_rulings`, no blocker, draft hash unchanged across the
  review, the 36 `M6V2/inner_v1` rows not void).
- **E-2 corrects the lead's own ruling B-2.** The batch confirmation had told the engineer to add the four
  unpinned import-closure files to `code_pin_targets()` when entry 2 is appended. That function lives in
  `gso_mt/runner.py`, which is code-pinned and which belongs to the fit-code class of ruling B-4, so the edit
  would have forced `CODE PIN CHANGE` lines and made every later run non-combinable with the 36 reference fits —
  destroying the combinability B-4 exists to protect. The substance of B-2 stands; the enforcement is now a
  dedicated test, and the labels are added only under the first entry that must change `runner.py` for an
  independent reason. The code-pin record is never rewritten, because its sha256 is a state key of every run
  record.
- The append of entry 2 and the new stamp row happen in one step, after the engineer pauses every queue and
  confirms it in writing (E-6), and after the GBM no-grab seeds and the stacks are done. The D2 grid then opens,
  on the no-grab label set only (E-5), with ρ·c_p nominal and its page citation owed in entry 3 (E-4).

### Corrections the lead made to its own record on 2026-11-12

- The part-6 header first read "13:20 EST"; the lead had written that figure from memory rather than from the
  clock and corrected it to the true write time, 13:14 EST. No registry row or frozen file cites the wrong
  figure. Lesson recorded: `date` is read immediately before any time is written, including in a section header
  and in a message to a workstream.
- Several messages sent to workstreams between 00:57 and 01:00 EST on 2026-11-12 carry self-reported times up to
  fifteen minutes ahead of the clock, for the same reason. No ruling file, registry row or frozen artefact is
  affected; the files in this part were all stamped from `date`.

## part 8 (section written 2026-11-12 01:23 EST)

### D4 AEGIS-Tap: the single test look is SPENT, and the claim is NOT met

The look ran once, started by the lead at 2026-11-12 00:56:02 EST and finished 01:19:41, exit 0. **`claim_met`
false. The label is `competitive`, and D4 does not count toward H-G4.** `holm_ok` false, `state_cluster_ok`
false, `seed_rule_ok` **true**.

- D4a, groundwater nitrate, AUROC. test_known (n 24,732, 214 positives): stack 0.9504, `pennino_rf` 0.9377,
  `pennino_rf_hist` 0.9501, `pennino_rf_hist_rich` 0.9490. test_new (n 6,558, **33 positives**): stack 0.9130,
  `pennino_rf` 0.7028, `pennino_rf_hist` 0.8949, `pennino_rf_hist_rich` 0.8922.
- D4b, surface-water DBP, test_known: stack 0.8637, `pennino_rf` 0.8271. The rest is in `results.json`.
- All eight paired D4a differences favour the stack and every one of the three seeds agreed in sign, but only
  four of the eight cleared Holm over eight, and the separate state-cluster family (m = 4) also failed.
- **The honest reading, recorded here so that no later write-up has to invent it.** Against the plain published
  incumbent on states it never saw, the model is far ahead: 0.9130 against 0.7028. Against the history-augmented
  versions of that incumbent it is indistinguishable: 0.0004 and 0.0014 on known states, 0.018 and 0.021 on
  unseen ones. The binding constraint is power, not performance — 33 positives cannot resolve a two-point AUROC
  difference — and the pre-registered rule is applied as written rather than re-read now that the numbers exist.
- Artefacts, all 0444 after the look: `TEST_LOOK.json` `9c1591b2…`, `predictions.parquet`
  `32c4ddec81fb884a4941433c12685e5b880a6146eb2d3c6198ee8e55f6efbe17`, `PREDICTIONS_SAVED.json` `297e800a…`,
  `SCORED.json` `3dfb978e…`, `results.json`
  `96982b0b8149a92a5d03c144b1c4c1182c364ecbbe748dae9efe64286d433eb1`. 219 registry rows under
  `taprisk/test_look`. The claim record ties the look to pid 3003203 on host `comet` and to the freeze sha256
  `c8e18904…241c`.
- **The project-wide commit hold is lifted by this look.** No rescore is authorised; a `--rescore-from-saved`
  disagreement would be a finding for the lead, never a second look.

### D7 AEGIS-TroutRefuge: the four decisions of the transfer design, made blind

`docs/preregistration/downstream_troutrefuge_transfer_lead_rulings_20261112.md`, sha256
`2ebe5afc0cf222fd49bb21a15a6bb6d09da5aaa240d67bf212340eddc7f45f13`, 0444; registry row **`0d6462029288`**
(`downstream` / `troutrefuge_transfer/lead_rulings`, 2026-11-12T06:11:53+00:00). The design note is now 0444 at
`c7404951…d35d`. Zero transfer rows existed when the rulings were written, so every choice was made blind.

- **The primary metric is the WITHIN-ecoregion AUROC, not the pooled AUROC.** Reasons, two of them from the note
  itself: only 7 % of the 460,485 pooled pairs are within an ecoregion and the note warns that a pooled
  "transfer" win "could be purely a better ordering of whole ecoregions"; and pooled AUROC *is* the inner-CV
  selection criterion, so numbers on it have been seen, while the within-ecoregion metric carries no prior
  knowledge. The power cost (33,644 pairs against 460,485) is accepted: a null is the correct outcome if the
  effect cannot be shown where it matters. Pooled AUROC becomes a no-weight secondary.
- **Bonferroni over the two tracks**, 2.5 % each, Holm within track, either track can earn the headline and the
  write-up names it. The engineer's reason is adopted verbatim: it does not depend on which track is called
  primary after the validation numbers were seen.
- **The configuration log stays at 36 of 40**, because the four re-fits are frozen configurations on a different
  training row set with nothing changed, as a CV fold is, and four of them are comparator re-fits. Hard
  condition: the four free slots may never be used after any transfer number exists.
- **The validation transfer event is approved, once**, under five conditions; nothing of the test event runs.

### M5-X SENTINEL-Bioassess cross-taxon track: FROZEN

`docs/preregistration/bioassess_x_freeze.json`, sha256
`ab4967e2af41d494d1b06929825987beea0485285bde8bb624c222b9ac092dc4`, 0444; the candidate record is now 0444 at its
unchanged `a4b506b6…4bebb`. Independent delta review verdict `freeze_with_lead_rulings`, no blocking finding; it
verified the 57-file snapshot and modes, the tree and 46-file scoring-closure hashes, 16 artefacts, 6 data pins,
the 974 / 439 / 20 test-row arithmetic and that all 12 per-target comparators are the development argmax, and it
found no sequence of commands, interrupts or restarts that yields a second look, a silent refit or a scored number
without a sealed artefact.

The freeze file was built programmatically from the candidate so that exactly the six `FREEZE_ONLY_KEYS` differ and
all 41 shared keys compare equal, which the loader requires and which the workstream then re-verified
independently. Ten rulings live in its `note` field; the three that change the procedure: **R-1** the workstream
runs claim, chunk and seal and the **lead** runs `--score` once, detached; **R-2** exactly one seal process and one
scoring process, started by hand, because the two commands are not serialised in code and two concurrent seals
could delete the sealed folder after the sealing row; **R-7** the rehearsal record's claim that "the abort is
recorded" is **false** (no `ABORTED_*` marker, 0 `look_aborted` rows, the kill was a SIGKILL) and the freeze note
is its correction, the pinned record not being edited. Also: the v11 event-Holm sentence is void and the one real
event family is applied post hoc to the sealed `events.json` (R-5); `cxr_swap(X-U)` is confirmed although weaker
than two alternatives, with all three figures printed side by side (R-6); the candidate builder is never run again
(R-9). The X claim waits for a free GPU rather than being opened across a long queue.

### M1 SENTINEL-Sonde: review back, and a preprocessing leak refused

Independent delta review of `sonde_arch_v2_deviations_v2.md` (`3ee34219…9bdb56`, unchanged across the review):
verdict `stamp_with_lead_rulings`, no blocking finding, 21 of 21 code hashes verified, `code_sha256` recomputed to
`f4de13a0…b015526`, 54 + 57 tests passing, zero rows of any v2 experiment, G-2, G-3, G-4, G-5 and G-7 met.
**The stamp is nevertheless withheld**, on F-03.

- **F-03, ruled (b), not accepted.** A 730-day reference window can end inside the val block, and although those
  val-block observations are never scored as rows of that variable, their mean and standard deviation normalise
  that variable's anomaly, which is a context input to the **fit** of other variables at the same site. The
  review's column-h counts make it concrete: 13 val-role site-variables for `temp_c_mean`, 10 for
  `spcond_uscm_mean`, 3 for `discharge_cfs_mean`. That is validation data entering training as a preprocessing
  statistic. It was arm-symmetric and could have been accepted with disclosure; it was refused because it
  inflates every validation score against an honest one and those validation-selected models go to a single test
  look, so the val-to-test estimate would be optimistic in a way nobody could later quantify. M1 blanks the
  affected anomaly inputs, registers the affected fit-row count, regenerates the package and passes a review
  limited to that diff before the stamp.
- **F-01, adopted and extended.** The guard pins only the `deviations_v2*` files and the 21 code files; it never
  checks the GBM ruling, the dev rulings, the amendment, or the frozen original-track modules the GBM arms
  execute. The stamp row will list all of their sha256 values and an edit to any of them is a stamp violation
  although the runtime guard cannot detect it; extending the guard to a pinned dependency list is now **required**
  in the next dated deviation, not optional, because a guarantee the guard cannot enforce is a weak one. §7's
  "the guard accepts nothing else" overstates and is corrected.
- **F-02, accepted conditionally.** `fit_var_nwp` refuses a GPU fit only when `process is None`, so a hand-built
  `GBMProcess` would bypass the lock, placement and foreign-process checks. Condition: only the two drivers ever
  start a GBM process, and the next deviation closes the hole with a test.
- **F-04, recorded.** An undisclosed third benchmark start exists —
  `$SENTINEL_RUNS/sonde/v2_smoke/gbm_timing.log`, 2026-11-10 18:52–18:54 EST, which died in a `k600_raymond`
  IndexError before any LightGBM call and so fitted and timed nothing. The lead set it 0444; sha256
  `eadb300984be1a36f883a8775e2b18dad2d7e0960b30488e7569c6b7570f09bd`. The count of benchmark starts is **three**,
  not two. A start that produced nothing is still a start.

### M4 SENTINEL-Toxin

The guard delta re-review returned `fix_then_rereview` over one narrow blocker (ruling G-2 implemented in the
guard suite but not in `tests/test_chemtox_arch_v2.py`, where four pre-pins-state tests would fail rather than
skip once the pins exist). Five lead rulings issued: **G-14** the H4 sealed-cell exclusion is applied as the
(CAS, species) pair, which is the projection of the triple and so never weaker, stated as a departure from the
literal wording of amendment §10.2 item 6; **G-15** the breach rule covers all four target-carrying files and any
later materialised target file; **G-16** G-5's "before any sealed row is read" is read as "before any sealed row is
**returned to a caller**", so the guard keeps its order — reordering would let a crash during the labels build
spend a block's only look; **G-17** the artefact-reuse and record rule; **G-18** the four pre-pins tests get
skip-with-reason guards before the pins are computed. The workstream has made all five fixes, killed 12 of 12
mutations (including both of the two it had to strengthen itself) and reports 391 passed / 7 skipped / 0 failed,
with a recomputed candidate `e7856862…2454` and 28 pinned files. A review limited to that diff is running; on a
pass the lead writes the pins, chmods the G-7 data files and writes the `chemtox/prereg_snapshot` row.

### M5-F

`ftestlook.py` is written to the M5-X v11 look structure rather than the v7–v7b text that stamped §12 cites,
because v11 is strictly stronger and the v7–v7b design is the one its own pre-test review rejected. It enforces
the condition itself: `assert_deviations_stamped` refuses every look until `bioassess_f_deviations.md` exists, is
read-only and carries a lead-written stamp row, so the module is inert until the lead stamps it. That file is owed
by the lead and will carry the v7–v7b supersession, the void event-Holm sentence, the R-cap factor, exit code 6
and the MEMLM input-form ruling.

**MEMLM.** The comparator runs at the published settings (1,000 trees per member, layer-2 regression on internal
5-fold out-of-fold predictions), never at 300 trees under its own name. The workstream's argument that feeding it
our Hellinger features is harmless "because that is a monotone per-feature transform" is **wrong**: `fdev.py:191`
defines the Hellinger value as `sqrt(count / sample total)`, a row-wise closure, so a taxon's value depends on
every other taxon in the sample, two samples with equal raw counts can order differently, and the fitted trees
genuinely differ. Ruling: both forms are run, the **stronger** is the comparator of record, the choice is made on
French rows (the cell the comparison is actually made on) and registered before any paired comparison, and if the
cost probe shows both forms affordable across all 432 cells per form then both are simply run and no choice is
made. The wrong sentence stays visible inside the append-only §9 line with a dated withdrawal below it; the lead
declined the offer to strike it, because that file's append-only rule is worth more than a tidy record.

## part 9 (section written 2026-11-12 03:20 EST)

### M4 SENTINEL-Toxin: the architecture-v2 pins are WRITTEN and the pool work is open

- `docs/preregistration/chemtox_arch_v2_pins.json`, sha256
  `e7856862a6a679f7d06e3f43a25652502601a1bddd90fc5b003b0d04382e2454`, 0444 — byte for byte what `make_pins()`
  produces. Registry row **`4919db34bd46`** (`chemtox` / `chemtox/prereg_snapshot`, 2026-11-12T07:56:54+00:00,
  `written_by` lead), carrying the pins sha256, addendum rev 1, the guard rulings and rulings G-14 to G-18.
  `verify_freeze()` passes. Six of the seven G-7 data paths set 0444 (two already were); the labels path stays
  `null` until the first look writes the artefact, per G-17.
- Before writing it the lead re-derived `make_pins()` and confirmed it reproduces the reviewed candidate byte for
  byte, re-hashed all 28 pinned repo files, and confirmed the labels entry is null. Note for the record: the
  amendment stamp of 2026-11-11 (row `0b9c47f967e9`) shares the `chemtox/prereg_snapshot` experiment, so the
  pre-check asserts that no **pins** row exists rather than no lead row.
- The narrow re-review of the fix diff returned **`pins_may_be_written`**, no blocking and no ruling-needed
  finding: the four skip guards verified under pins-exist, block-authorised, labels-artefact and both conditions
  with an empty guard-call log; `_sealed_pairs()` confirmed to be literally the projection of `_sealed_cells()`;
  reverting exactly the five named entries reproduces the previous candidate byte for byte, so no sixth entry
  moved; 398 collected, 391 passed, 7 skipped, 0 failed; and **43 of 43 mutations killed on the reviewer's own
  harness**, including the six that survived the first review and three the reviewer invented. The workstream had
  strengthened two of its own mutations unprompted (M10 needing an H4 row on the T6b-held unit, D14 needing the
  call site rather than the helper).
- First pool job: `m4_embed_cache` (MolFormer-XL embedding cache), CPU, 6 threads, PID 3084340, 2026-11-12
  02:58:44 EST. The pool holds 2,010 unique structures rather than the ~7,000 the plan assumed, so the 2 GPU-h
  budgeted for the cache was handed back and the 95 GPU-h ceiling is untouched. First sanctioned read returned
  32,106 pool rows, the pinned figure.

### M2 SENTINEL-Orbit: rulings 02 — the nine readings and the loader review

`docs/preregistration/orbit_arch_v2_lead_rulings_02.md`, sha256
`61a3e4cbcba83495237274316be860bed72f32c34c7460656562b86e2a4ae097`, 0444; registry row **`9fb9e3f8c3a0`**
(`orbit_arch_v2/lead_rulings_02`, 2026-11-12T08:15:33+00:00). Releases nothing.

- **No objection to any of the nine readings**, each checked against the stamped amendment, the stamped rulings
  and the frozen protocol rather than against recollection. Verified rather than assumed: the selection-cell rule
  quoted from the amendment ("≥ 200 quantified rows in ≥ 20 role blocks … otherwise `valxany_lake`"); the
  small-lake threshold against both the amendment and frozen protocol §11.4 (`Lake_area` < 1 km²); and
  `ntu_class()` in `scripts/train/orbitv2_comparators.py`, which really does `raise SystemExit` rather than guess
  when `turbidity_unit_class` is absent.
- Conditions on five: (c) a per-claim-target list of which families were fitted and which §3.5 or §2.5 row each
  answers, before the first validation number — a missing family is a gap, not a saving; (d) the MDN_B imputation
  median on the fit cell only, registered, identical for every member and arm; (e) out-of-fold stacking features
  without exception, on §3.5's fold assignment; (f) the counts deciding the Track N cell registered before any
  score on either cell; (h) a target recorded as skipped only on a count decided before any score of it, with the
  skipped targets listed beside the scored ones — "skipped" must never become a route for a badly scoring target
  to leave the table.
- **L-01.** The builder had no code gate tying `--mode build` to the R-21 review: a smoke build or a build to a
  non-default `--out` could read real train- **and val-role** new-target values, and "(once)" was enforced only
  for the default folder. Ruling: the builder refuses **any** value-reading build, in any mode and to any
  `--out`, until a lead gate row exists carrying the six reviewed hashes; **"once" is once in total, not once per
  output folder**; a `--limit`, `--no-added`, `--sets` or `--base-version` run that reads a real value is a
  value-reading build whatever it is called; a test per refusal.
- **L-03 — the lead ruled against its own first reading.** The context-store pin lists every chip id of both
  stores, including protected ones. The lead's instinct was that an id-only integrity index leaks nothing usable,
  so R-21 could be read as covering label values and row-level content. That reading was **refused**: R-21 names
  chip ids explicitly and a stamped prohibition is not narrowed to make an implementation convenient. The pin
  must therefore hold no protected chip id — the non-protected ids in full, and for the protected part a count
  and a sha256 of the withheld list — be covered by the audit wherever it lives, be written only on a completed
  build, be removed on a failed one, and never be an input to a fit or a selection.
- **L-04.** The test fix is accepted. The remaining three are changes inside `devm.py`: the audit **raises**
  rather than only logging and its outcome goes into `info.json`; an empty or implausibly small key set is a
  failure and `--no-added` either includes the WQP protected keys or it is not a value-reading build; and the
  comparison covers site-dates, `row_src_id` and `item_id` as well as row ids and `store:chip`, does not skip
  categorical columns, and parses JSON rather than tokenising it with a regex.

### M7 SENTINEL-Lite: an fp16 evaluation defect, a genuine instability, and a new code state

Two of the four DenseNet comparator arms could not be scored (`litev2_P3a_lr3e-4_eval` exit 1 at 2026-11-11
20:08:22 EST, `litev2_P3b_lr3e-4_eval` exit 1 at 2026-11-12 01:36:17 EST, both `non-finite predictions on
national_val`). **The lead found this by reading the status file, not from a report**; the workstream's watcher was
a 30-minute monitor that expired with nothing re-arming it, and its 14:37 report of "nothing has exited non-zero"
became false 5.5 h later with no one checking. The gate behaved correctly throughout and no candidate fit started.

Diagnosis, from the saved checkpoints with no refit: **two separate causes.** (1) Ours — the evaluation forward
pass ran under fp16 autocast inherited from the training config; for `P3b_lr3e-4` seed 2 the 17 non-finite rows
are entirely that artefact and predict 0.29 to 1.30 in fp32. For the stable arms fp16 and fp32 agree to a median
of 0.0002 and at most 0.016 in log10. (2) Not ours — `P3a_lr3e-4` seed 1 and `P3b_lr3e-4` seed 0 predict up to
10^1,493.8 and 10^510.7 units on 22 and 44 chips of 2,020 **even in fp32**, with every weight finite and final
losses of −0.59 to −0.69 against −0.71 to −0.72 at 1e-4. `val_p2` is clean for all four arms at both precisions.

- `docs/preregistration/lite_arch_v2_lead_rulings_02.md`, sha256
  `c95bffe0ee6db98e7fc923d7b2a58a78d5f26be3c1b54896572582c3ba96eb14`, 0444; registry row **`9a52a3b70870`**
  (`M7-lite` / `lite/lead_code_state`, 2026-11-12T08:19:05+00:00). Dated deviation file
  `lite_arch_v2_deviations_20261112.md` (entries 12–15) set 0444 at `8570f12f…659e`.
- **L-1.** fp32 evaluation, and a re-score of the four DenseNet arms **only**, from saved checkpoints, no refit.
  This lifts "nothing registered is re-scored" for those four and nothing else. The reason, recorded so the
  exception cannot be cited loosely: that rule exists to stop a number being recomputed because somebody disliked
  it and to stop a spent look being reused, and neither applies — these are comparator *validation* rows, no look
  is spent, and the cause is our own defect. fp16 rows kept and named in `extra.supersedes`; fp32 artefacts
  written with a `_fp32` suffix; `--rescore-fp32` refused for a candidate, for any other comparator, for a second
  re-score and for any stage but eval, with a test each. **Not a precedent.**
- **L-2.** Both 3e-4 arms register with whatever the frozen scorer returns; where the primary metric is not
  finite the arm is recorded as *unstable at 3e-4 — MdSA not finite* with the counts in `extra`, plus a median
  |Δlog10| clearly labelled as a descriptive statistic and not a protocol metric. No clipping, no winsorising, no
  post-hoc change to any comparator's predictions — and none was proposed. The workstream's justification is
  adopted in its own words: an unusable comparator is trivially beaten, so reporting it honestly costs the
  candidate nothing and hiding it would cost the record everything. Wording conditions: the instability is a
  property of **the published recipe at that learning rate in our hands**, never of DenseNet; and every table
  reporting it also reports that `val_p2` is clean at both rates.
- **L-3.** The frozen `R.log_scores` writes `Infinity`/`NaN` tokens into `extra.secondary` for non-finite
  mean-based secondaries. The frozen writer is **not** touched and no existing row is edited; the affected rows
  are listed in the dated deviation file; and **the benchmark release must emit strict JSON** (those values as
  `null` with a `non_finite` flag naming the token) from an unedited archive.
- **L-4.** The two diagnostic minutes on GPU 0 are logged as a ledger line marked as a diagnosis, because the
  ledger's job is a complete account, not a selective one.
- **L-5.** `litev2_code_sha256_20261112.json` (`bdec91d0…4047`, 0444) describes the code that runs from now on;
  `litev2_code_sha256_20261110.json` (`563894b9…cafe1`) remains the record of what was stamped and the stamp row
  `5879088974eb` still pins it correctly as a historical statement. **The stamp stands** — the four stamped files
  were re-hashed and are unchanged. Any further change to a file of the new record voids the stamp again until
  the lead writes another row.
- Tests on the new code state: 127 passed, 0 failed over twelve `test_litev2*.py` files; the 4-state closure test
  still fails as the record of deviation 10.
- **Standing rule for every workstream, adopted from the workstream's own sentence:** *the gate, not the chain, is
  the acceptance test.* Exit codes, registry rows per arm and target, and the gate's own missing list — all three,
  checked before a block is called done and quoted when it is reported.

### M6 SENTINEL-Hydro: ruling C-2 WITHDRAWN

A sixth load-guard kill at 2026-11-12 03:08:15 (load1 48.47, `g2_nograb_s2`, 1,627 CPU s; total **24,760 CPU s**
over six kills) triggered the reconsideration the lead had promised. **C-2 is withdrawn.** The accounting, stated
without flattering the decision: it did not fail — it delivered five of the six no-grab seeds in parallel, faster
than one worker would have — but with one seed left on the critical path concurrency bought nothing while the toll
continued, **and the premise lapsed**. The lead authorised it at load 29 of 48 cores on the argument that the
second worker would fill idle capacity; it no longer did, because the lead then authorised three CPU chunks for
the M5-X look and M4 started its embedding cache. That is the lead's misjudgement to record: a relaxation
justified by a load figure that other work the lead also authorised then consumed.

Executed 03:10–03:11 EST: the non-critical grab-form `g2_sel_s2` killed by PID (3,155 CPU s, re-queued), the
second worker gone, and a single unguarded worker `cpu4` (PID 3100179) under the stamped baseline running
`g2_nograb_s2`, then `stack_d3`, `stack_ref`, `stack_ref_w`, `table_rescore`. **No second CPU worker without a new
written ruling**, whatever the load does. Reverting to the stamped baseline needs no authorisation because it
removes a deviation rather than adding one.

### M5 SENTINEL-Biota: the X look is claimed and running

Claimed 2026-11-12 01:22:26 EST against freeze `ab4967e2…2dc4`; 1,046 units planned (861 leaf, 111 event-direct,
74 event-climatology; 168 GPU); test inputs loaded label-free (X-L 973 of 974 split rows, X-U 8,121 of 8,121).
The workstream independently verified the freeze file differs from the candidate in exactly the six
`FREEZE_ONLY_KEYS` with all 41 shared keys equal and no key dropped.

**Machine load.** The lead authorised three concurrent CPU chunks at 02:59 (load 31) as a this-look-only
relaxation of campaign rule 5, then at 03:16 (load **63** on 48 cores) had the workstream **drain to two** and
hold, with a return to three only below load 30 and only after telling the lead the figure. Both the grant and the
drain are recorded verbatim in the look's chunk bookkeeping. Measured unit costs at full size: TabPFN 405 s per
unit on GPU (not the ~90 s estimated from the capped rehearsal), RF family ~241 s per unit on CPU.

**MEMLM.** Both input forms across all tracks and seeds would cost about 500 CPU-h at the 60,000-row cap, which is
not affordable, so the fallback applies: the form is decided on the first French track and seed with both
measurements registered before any paired comparison. The lead declined the two alternatives offered — seed 0 only
would weaken the comparator's seed coverage exactly where our own claim needs per-seed evidence, and extra
concurrent CPU jobs for a comparator that is not on the critical path is a relaxation the lead would not grant.

### D7 AEGIS-TroutRefuge

Condition 1 of the transfer rulings is satisfied by the single row `0d6462029288`, whose `extra.sha256` names both
the rulings file and the design note at their hashes; the workstream was right to ask rather than add a second row
for a file already registered. The validation transfer event is released under that row and the other four
conditions. The D4 write-up is accepted: `docs/preregistration/downstream_taprisk_test_results.md`, sha256
`577d50d78104d4fa9cf4e58f5d3a7795d3396bce4002ec07c1b10671a7d21c44`, with the label in the first paragraph, the
four gap numbers printed rather than characterised, "33 positives" next to every unseen-state interval, and zero
occurrences of "beat" in any form. It also records, with a note that a single nominal interval inside a failing
family is not evidence, the `pennino_rf_hist_rich` state-cluster comparison at +0.0208 [+0.0004, +0.0459], p
0.044 — which is the right way to handle a tempting number that is in the output.

## part 10 (section written 2026-11-12 03:25 EST) — a project-wide GPU rule, and a possible helper bug

(Header corrected from 03:26 to the clock value 03:25, the fourth such slip in two days. The lead has
changed its method rather than repeating the lesson: section headers are now generated from the output of
`date` in the same command that writes them, never typed from an estimate. No registry row or frozen file
has ever carried one of these wrong figures, because those take their time from `date` directly.)

### Rule 7 (new, binding on every workstream): a memory threshold is never a substitute for a restricted card list

Every GPU job names an **explicit permitted card list** and a **minimum-free-memory figure**, together, and states
both when it reports the job. A card is never taken on a memory test alone.

The standing example, verified by the lead on 2026-11-12 at 03:25 EST: **GPU 9** had its project lock free and
**6,094 MiB free**, which would pass a 6 GB threshold — and 4,917 MiB of it belonged to **another user's process,
PID 3072379**. An unrestricted card list plus a 6 GB figure would therefore have put a SENTINEL job on another
user's card, which the campaign forbids absolutely. The 10 GB convention several workstreams had been using was
masking that risk rather than addressing it: it happened to exceed what was free, which is luck, not a safeguard.

This rule was earned by the M7 workstream, which raised the 6 GB question to the lead rather than lowering the
figure quietly, and then noticed the GPU-9 hazard on its own.

### A correction to M7's explanation, and an open question for the lock helper

M7 reported the GPU-9 occupant as "invisible to my compute-apps query". **That is not so**, and the lead checked
rather than accepting it: `nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory` lists PID 3072379 holding
4,917 MiB against GPU 9's UUID `GPU-67e946d6…`. The process is plainly visible to that query.

So the failure is not in `nvidia-smi` but in whichever occupancy check M7's chain consulted, and the distinction
matters: "our detection can be blind to another user's process" and "one workstream's check has a gap" call for
different fixes. M7 has been told to find which it is, with the function and line, **before taking any card**, and
to report to the lead before fixing it if the fault is in `sentinel.core.gpu` or `unoccupied_gpus()` — that helper
is used by six workstreams, M2 was launching GPU jobs on the strength of it at the time, and a change to shared
infrastructure is the lead's to rule on rather than to discover.

Until that is settled, rule 7 is the protection: the narrow list holds the line even if a memory test would not.

### Allocation decision of the same minute

M7's fp32 re-score chain (4 jobs, about 1 GPU-h, blocking the H3 comparator gate and therefore every candidate
fit of that round) was left to **poll and wait** rather than given a card, because the three cards this project
held were an M2 SSL seed each on GPUs 0, 5 and 8 and the M5-X claimed look on GPU 1 — all authorised work on its
own critical path. Killing a mid-flight training run to save about forty minutes wastes more than it buys. M7 was
right to put the choice to the lead and right not to ask another workstream to yield.

## part 11 (section written Thu 12 Nov 2026 3:30 AM EST)

### Rule 5 applies to test runs, and GPU 2 is out of the hard cap

Two findings of the same half hour, both about resources rather than science, both recorded because they were live
rather than hypothetical.

**Rule 5 covers a pytest run.** At 03:29 EST the one-minute load average was **67.4 on 48 cores** and rising. The
largest consumers were not fits: `tests/test_sonde_v2.py` was running **twice concurrently**, PID 3089459 at 883 %
CPU with 151 threads and PID 3115850 at 875 % with 149 — about nine cores each, a third of the machine, spent on
a test suite while five workstreams shared the box and a claimed, unrestartable test look was among them. Rule 5
says at most 6 CPU threads per job; nobody had read a test suite as a "job", which is a defect in how the lead
wrote the rule rather than in anyone's compliance. **Clarified: a test run is a job.** Every pytest invocation
sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `NUMEXPR_NUM_THREADS` to at most 4, and two
runs of the same suite are serialised rather than run in parallel. If a thread cap makes a timing-dependent test
flaky, the workstream reports it and names the test instead of raising the cap.

**GPU 2 removed from the lead's hard cap.** `$SENTINEL_RUNS/.gpu_locks/ALLOWED` read `0,1,2,3,4,5,6,7,8,9` from
2026-11-10 11:52 until 2026-11-12 03:27 EST. GPU 2 is the card another user has held for days and which the
campaign forbids absolutely, and at 03:27 it had **6,426 MiB free** with that user's PID 3082781 on it — so any
SENTINEL job using the lock helper on its default `MIN_FREE_MB` of 3,000 would have been handed it. The only
protection was each workstream's own guard, which the lead could not assume existed. The cap is now
`0,1,3,4,5,6,7,8,9`, the file is back to 0444, and the previous content is kept at
`scratchpad/lead/ALLOWED.before`. GPU 2 is unreachable through the helper whatever a job asks for.

This was found only because M7 put a memory-threshold question to the lead instead of lowering the figure quietly,
and then audited the helper when told its first explanation was wrong. The audit's conclusions were verified by the
lead independently: 11 rows in the compute-apps query, `MIN_FREE_MB = 3000` at `sentinel/core/gpu.py:47`, the
design stated in the docstring at lines 17-20, and no occupancy test in the module at all.

**A wart noted while checking, not yet fixed.** `ALLOWED = [... if g in _CAP] or _CAP` means a job whose requested
card list falls entirely outside the cap does not fail — it is handed the **whole cap**. A job that asked for one
card can receive nine. Harmless now that GPU 2 is out, but a job asking only for a forbidden card should refuse
rather than widen. M7 has been authorised to prepare a patch to `acquire_gpu` (release the lock and keep waiting
if the card carries another user's PID; replace the `or _CAP` fallback with a refusal) **as a patch file for the
lead to read, not as an applied change**, because six workstreams depend on that helper. Rule 7 remains the
protection in the meantime.

### The truncation rule

M7 traced its own wrong claim to `head -8` on an 11-row listing, after `tail -45` on a registry count had earlier
made three re-run rows look missing. Adopted project-wide in its words: **when a command's output is the evidence
for a claim, it is not truncated** — rows are counted against what was expected, and any shortening for
readability is stated together with the full count.

## part 12 (section written Thu 12 Nov 2026 3:53 AM EST)

### D7 AEGIS-TroutRefuge: the validation transfer event is NEGATIVE on the primary metric

Run once under row `0d6462029288`, 927.5 s, 30 rows under `troutrefuge/transfer_val/*`, no test-cycle row read.
**The transfer decision rule is not met, and could not be: one of the six differences is negative.**

- **Primary, within-ecoregion AUROC** (the metric the lead substituted blind): challenger 0.7826 [0.7231, 0.8351].
  Against the RF occupancy incumbent **+0.0198 [−0.0091, +0.0509], p 0.111** — no separation. Against the
  published **MSST** thermal score **−0.0231 [−0.0782, +0.0276], all three seeds negative** — a published
  "rank by summer temperature" score orders reaches inside an unsurveyed ecoregion *better* than the model.
  Against MAST +0.0208 (p 0.387) and the feature-matched RF +0.0159 (p 0.213), neither separating. Only the two
  weak baselines were Holm-rejected: air-water +0.1031 and logistic-on-geography +0.1270. **2 of 6.**
- **Secondary, pooled AUROC** (the metric the lead rejected): challenger 0.9169, **+0.0233 [+0.0101, +0.0395]
  against the RF incumbent, Holm-rejected**, 4 of 6 rejections. **On the metric we rejected, this looks like a
  win over the incumbent.** On the metric that asks the transfer question, it is not one.
- The design predicted the mechanism exactly: 33,644 within-ecoregion pairs against 460,485 pooled — **7.3 %** —
  with NAP, UMW and SAP holding 73 % of them. Only 3 of 9 blocks pass the power rule and the challenger is behind
  the incumbent in 2 of those 3. The events power rule is met at the pooled level (379 positives, 89 HUC4), so
  the negative is not a power refusal.
- **This is the clearest vindication of the method so far.** The metric was changed on 2026-11-12 at 01:11 EST
  with zero transfer rows in the registry, on the argument that a pooled win could be "purely a better ordering
  of whole ecoregions". It was. Had the pooled metric stayed primary, the project would now hold an apparent win
  that was an artefact of between-region contrast.
- Both metrics are reported side by side, with the dates, and the write-up states that the pooled figure would
  have supported a claim and the within-ecoregion figure does not.
- **The track still goes to its test look**, on the pre-registered schedule, expecting a reported negative. The
  reason is recorded because it generalises: if test looks are spent only where validation looks promising, the
  set of test results the project reports is a biased sample of the work done, the declined looks are invisible,
  and every negative that is reported does double duty as evidence that negatives get reported.
- Three rulings on the engineer's judgement calls: the strongest-simple baseline is the one the **primary** metric
  picks (logistic-geo; the conclusion is unchanged either way); the queued registry writes are correct for a
  validation event but **forbidden for the test look**, where the claim row is written first so that a crash
  spends the look; and the duplicated air-water fit is accepted with its numerical-identity test named, on
  condition it is re-verified or removed if the original ever changes.

### M2 SENTINEL-Orbit: the headline does NOT clear §15.1

Development, dev_v5, `valxval_lake` (n 1,374, 112 role blocks). Selected `satwq_v5_noaug`, chl-a MdSA 48.565
against MDN_B 52.489: **paired role-block bootstrap −3.925 [−9.075, +0.803], p 0.115**, water-body CI
[−8.597, +0.810], per-seed −0.044 / −2.303 / −2.171 / **+0.778** / −4.350, `all_seeds_better = False`. The seed
condition of §15.1 holds; **the interval does not**. A 7.5 % relative edge the data cannot separate from zero
against the strongest comparator. It separates from every other comparator (GBM-imagery-context −8.782
[−18.577, −0.159]; GBM-imagery −7.170 [−13.704, −1.563]; the rest p 0.000).

- **Event track, the awkward part:** the derived route's absolute AUPRC is 0.8650 [0.8250, 0.9190], it beats
  MDN_B on Brier (−0.0117 [−0.0197, −0.0027]) but not on AUPRC (+0.0147, interval spans 0), and it is
  **indistinguishable from predicting the event directly** (ΔAUPRC +0.0073 [−0.0097, +0.0183], ΔBrier −0.0003
  [−0.0033, +0.0044]). So the derived architecture is not what is doing the work, and 0.865 may never be reported
  as an achievement without that sentence. Both records now carry it.
- Nothing is re-run to tighten the interval. If chain9's SSL arm wins the §6 re-application, the lead gets a
  deviation and a fresh per-seed table.
- V1 selection row `6e7d3d36dcd6`; comparator family list `orbit_comparator_family_list_20261112.md` approved,
  with the published index retrievals, the global median and MDN-GLORIA/official **added to §6.4's descriptive
  block** at the lead's instruction — not claim comparators, but the comparison a practitioner will actually ask
  for, and reporting it only on development data would answer it where nobody checks.

### M7 SENTINEL-Lite: the comparator gate is CLOSED and the candidates are authorised

All four DenseNet arms re-scored in fp32 (exit 0 each); fp16 → fp32 moved the two 1e-4 arms by at most 0.31 MdSA
points, the fp16 rows kept and named in `extra.supersedes`. **`H.missing_comparators` is empty for both blocks,
verified by the lead's own call**, with 128 rows under `litev2_val_national` and 21 under `litev2_val_p2`. The
first candidate chain (`anchor_lite`, seeds 0-2, warm-started from the registered config-3 re-run checkpoints,
no fallback) was launched 03:43:19 EST and is queued behind other workstreams' GPU jobs. **The comparator set is
frozen: a comparator added or re-scored after a candidate fit exists would be a different experiment.**

- The two 3e-4 arms turned out **scorable** — MdSA is a median and 37 and 40 absurd rows of 2,020 do not move it
  — so entry 13's conditional clause never triggered and stands as written.
- **The workstream then volunteered the qualification that matters**: most of those absurd predictions fall on
  chips with **no label for that target**, so they never enter a metric (only 16 of P3a's and 40 of P3b's worst
  rows are labelled). Its own comparator's respectable median is therefore partly an accident of which chips
  carry labels. Recorded in `lite_arch_v2_reporting_note_20261112.md`, sha256 `62139ea4…d5c8`, 0444, with the
  rule that **no 3e-4 number is ever reported bare**.
- L-3 turned out to have nothing to list: zero M7-lite rows carry a non-finite float anywhere in `extra`, because
  the scorer's finite-label mask drops the overflowing rows. The release-tooling rule stands with no affected row.

### Shared infrastructure: `sentinel/core/gpu.py` changed by the lead

Row **`3c8ae5f9288b`** (`campaign/lead_gpu_helper`); `a2c79b40…e77d` → **`2a10c92c2c19f720849b022f9a86cfb897f73e98dddfbf24a301ee12d84fa1de`**, 0444, written as a patch by
the M7 workstream, **reviewed line by line and applied by the lead** with an atomic replace after a compile check.
Two defects closed: `free_mb()` and `compute_pids()` returned `{}` for both "unreadable" and "nothing running"
and `acquire_gpu` read that as "nothing in the way", so **one transient nvidia-smi error disabled the memory
check and the new foreign-process check together and handed out a card on the flock alone**; and
`ALLOWED = [...] or _CAP` silently widened a request that fell outside the cap. Both now fail closed. The lead
verified five fail-closed behaviours on the **installed** module with its own harness, not the author's.

- Row **`63b40ab2e521`** records the test suite. **The first version was rejected**: it loaded `gpu.py` from its
  own directory, so in `tests/` it errored on collection and, had a `gpu.py` ever been placed beside it, would
  have reported green while testing a stale copy indefinitely. The rewritten file imports `sentinel.core.gpu` and
  adds three guards nobody asked for — one failing if the module under test is ever a neighbour of the test file,
  one asserting the patched names and that the `and free and` fail-open is gone, and **one that reads the lead's
  live cap file and fails if GPU 2 ever returns to it**. 18 passed alone, 32 with `test_litev2_launch.py`.

### M5 SENTINEL-Biota, French track: deviations written and stamped

`docs/preregistration/bioassess_f_deviations.md`, sha256
`25bfdaa2f2cea1c639c1d1be241eef05bbcfa29e1c125d7baa6e6d6df5d93775`, 0444; row **`1be86917490c`**
(`bioassess_f/deviations`). Entries D-1 to D-5: `ftestlook.py` built to the M5-X v11 look structure rather than
the v7-v7b text stamped §12 cites, because v7-v7b is the design its own pre-test review rejected; the v11
event-Holm sentence void as applied to the event track while the one genuine family is applied post hoc to the
sealed `events.json`; the dry-run R-cap factor and chunk exit code 6 as implementation detail; the MEMLM ruling
with the withdrawn monotonicity argument; and the record of why the wrong sentence stays visible in the
append-only comparator file. **It satisfies `ftestlook.py`'s gate only** — the F look still waits for G2, G4, the
French pull and the lead's go. The **X-track protocol was found writable while a claimed look ran under it** and
is now 0444 at `d5ba296d…7d1`.

### England (T-E): the four open items ruled early, with the data unseeable

`docs/preregistration/hydromet_ea_lead_rulings_01.md`, sha256
`279af8b20e40670dd6a485522ef224797e4361e91c93dc75b65579160989e957`, 0444; row **`c54aa0c085a0`**. Ruled with
**0 `M6EA` registry rows and neither split file on disk**, about a week before the forcings land.

- **E-1.** Gate G-D1b on a cell below the power minimum is **direction only**: the point estimate decides, the
  interval is reported with no weight, and the gate can only **block** — it never licenses a claim. G_eff 6.53
  (temperature) / 6.18 (DO) against the minimum of 8, stated wherever the outcome appears. The fine-tuned cell at
  G_eff 3.1 decides nothing at all. **The minimum of 8 is not lowered.** The gate was kept rather than dropped
  because a bar that vanishes when power is short disappears exactly when it is least convenient.
- **E-2.** The role tie-break takes the most closed role, test before val before train — confirmed while it
  affects 0 stations, because a rule settled when it costs nothing cannot be argued about when it costs something.
- **E-3.** M1's split-file contract confirmed with three conditions (M6 reads the contract fields only; a
  violation is a hard failure; an **empty** `m1_test_groups` list is valid and is not a missing file), plus the
  lead's addition that a rewritten M6 split makes M1's file **invalid** rather than silently applying to a
  different split.
- **E-4.** The 1 km reach-distance rule approved as a **data-quality** rule, symmetric in both domains, with the
  drop counts (1,625 of 1,712 train-role and 279 of 300 val-role US locations kept) disclosed in every write-up
  because they change the training set.

### A mistake of the lead's own, caught by its own assertion

Writing the M5-F deviations row, the lead filtered `results/registry.jsonl` with `"bioassess_f" in line` and then
tested `"test" in experiment` — a **substring** filter, the exact mistake the lead has told three workstreams not
to make. It matched the 2,180 rows of the unrelated A-track experiment `bioassess_test`, whose lines carry the
string elsewhere. The pre-write assertion failed and stopped it. Fixed to filter on
`experiment.startswith("bioassess_f")`, with the reason written into the script so the next reader does not
repeat it. Nothing was written wrongly; the lesson is that the assertions are load-bearing, not decorative.

## part 13 — 2026-11-12 05:43 EST: two blocking refusals, a stamp held, and two instances of one error of mine

Written at 2026-11-12 05:43 EST, with the header generated from `date` in the same command that appended it — the method change I
made after four timestamp slips, now standing.

### 13.1 SENTINEL-Orbit: the build gate refused, and my own audit clause was impossible to satisfy

The independent review of the L-01/L-03/L-04 diff returned `fix_then_rereview` and I upheld it: no gate row, the
value-reading dev_v5m build stays shut. Rulings G-01..G-07 in `docs/preregistration/orbit_arch_v2_gate_lead_rulings.md`
(sha256 `05c76481f715e670e768f6cd8e34f3817b62792200d308b02d0ce6c1120cc8e6`, 0444, row `d5fbb6d0fb5c`).

The finding that matters most is mine. The audit clause I wrote forbade a protected `item_id` in any string column
of the dev table. `item_id` is a Sentinel-2 **scene** id, many-to-one over rows, and 10,266 of 54,733 dev base rows
across 2,449 scenes share one with a protected row — while `check_base_rows` is one-to-one, so no row can be
dropped. **No run of that code could ever have produced the cache**, and the failure would have landed after the
build row was appended, spending the single permitted build. A clause no input can satisfy is not a protection; it
was a drafting error. G-01 narrows it, replaces it with a disclosed count rather than silence, and demands one
figure I expect to be zero and will not assume — the shared `(site_id, item_id)` pair count. I have recorded that
the narrowing was decided after seeing the measurement and therefore cannot be called blind; what keeps it honest
is that it was forced, since no choice of data could have been favoured.

G-02 fixed 11 protected chip ids reaching the pin through `errors="coerce"` on 93 timestamps without fractional
seconds, in the fail-closed form: parse with `format="ISO8601"`, raise rather than coerce, and withhold every
index chip not positively classified. The workstream then asked a sharp question — whether the index parse should
raise as well — and the answer is no, for a reason worth keeping: a dev row that cannot be classified **raises**,
because it is entering the table and would otherwise be admitted with unknown status, while an index chip is
**withheld**, because a candidate we need not use costs nothing to exclude. Both are fail-closed; they differ in
what closed means for that population. Because withholding is silent where raising is not, I required a tripwire,
and it exists: `MAX_UNCLASSIFIED_FRACTION = 0.01`, which never fires on today's 93-in-307,748 but catches a future
format change that would quietly shrink the context store.

G-05 produced a project-wide rule after a test needle matched a `def` line and passed its own mutant 14 of 14: **a
source-text needle is not an ordering guard anywhere in this project.** An ordering claim is demonstrated by
execution or it is not demonstrated. The workstream re-implemented it through a stub harness, showed the mutant
failing, and restored the builder byte-identically.

### 13.2 SENTINEL-Sonde: I ordered the residual leak fixed rather than disclosed, and held the stamp

The narrow re-review returned `stamp_with_lead_rulings`. Rulings F-1..F-3 in
`docs/preregistration/sonde_arch_v2_f03_lead_rulings.md` (sha256
`e240cf726c239ac7845775ae855a948475f9a83399ec0fd3469e721e846c4ce2`, 0444).

F-1 is the substantive one. Two scalars per variable — the per-variable static standardisation — were computed over
fit site-variables whose reference window ends inside the val block, so a val-block statistic entered training
inputs. The review offered me accept-as-disclosed or fix-and-re-review. I ordered the fix, on three grounds in
order of weight: it is the same bright line as F-03, and **a bright line that bends for a small magnitude is not a
bright line**; the val block is what performs model **selection**, so of all the places a small leak could sit this
is the worst; and the repair is confined to `data_v2.py` while the disclosure would have put a live leakage caveat
in the methods section. Decisively, nothing has been fitted, so it is a pre-fit correction and not a retraction.

F-2 refused to defer three guards that pass their own mutants to a later deviation — the same day I made that a
project-wide rule for Orbit, the same standard applies here, or the rule is about one workstream. F-3 records that
the package's §8 overstates: V12b corrects F-07 and the five GPU behaviours but not F-06 or F-09, whose lines are
unchanged, and the stamp does not bless the overstatement.

**I held the stamp instead of writing it.** I consulted the live guard rather than assuming, and it reported
`stamped: False` because `data_v2.py` and `tests/test_sonde_v2.py` already differ from the stamped §6 list — the
F-1 and F-2 work in flight. A stamp row written now would carry a `code_sha256` the guard rejects: a stamp that
does not stamp, which is precisely the failure I had just ruled against twice. Reading `parity.py:81-92` showed the
mechanism was already designed for this: the guard parses the code list from **every** file matching
`sonde_arch_v2_deviations_v2*.md` in name order and a later file overrides an earlier one, so an append-only
follow-up can carry the new list without editing the pinned package. One stamp, after the re-review.

### 13.3 Twice in one night I changed files that other work was verifying

G-03 records me authorising an edit to `looks.py` while an independent review of that file was open. **F-4**, in
`docs/preregistration/sonde_arch_v2_f03_lead_rulings_addendum_01.md` (sha256
`efd519a861af65d1800ed3d630f6001f9380efd50271423eff4959edacd41731`, 0444), records me *applying* the fail-closed
`sentinel/core/gpu.py` change while the M1 review was open. I found the second one myself, by checking all 15 files
of the package's §0 second table against disk before writing the stamp row: fourteen matched, `gpu.py` did not
(table `a2c79b40…`, disk `2a10c92c…`, change row `3c8ae5f9288b`). The table whose entire purpose is to catch
edits the guard cannot see was stale on exactly such a file, and I was the cause.

Neither edit was wrong on its merits. The fault is that I changed files other work was in the middle of verifying
and told nobody. The procedural fix is mine, not any workstream's: before applying or authorising a change to a
shared module, check whether that path sits in an open review's file set or a declared dependency table, and tell
the reviewer and the workstream in the same action that applies the change. **A hash table a reader cannot trust is
worse than no hash table, because it reads as verification.** F-4(d) requires the rule to be cited the next time I
touch a shared module, so it is visibly in force rather than recorded once.

The addendum is appended rather than merged into the rulings file, which was already 0444. I require append-only of
every workstream and will not exempt myself to tidy a ruling I had already issued; the sequence — F-1 to F-3
written, then F-4 found — is part of the record.

### 13.4 SENTINEL-Lite: the first new architecture of round v2 trained, and lost

ANCHOR-Lite completed three seeds cleanly (0.3804/0.3484/0.3332 GPU-h, 40 epochs each, 1,404,616 parameters,
`loss_events: []` on every seed) and is beaten: Secchi MdSA 35.70 (2nd of 22), turbidity 97.76 (10th of 21), TSS
97.39 (13th of 22), chl-a bal-acc 0.421 (3rd of 21), `val_p2` FNU 283.49 (18th of 21). The frozen §8a label fails
at the first fence and nothing from slot 7 is written as an achievement.

I asked whether the LightGBM anchor had been scored **alone** on the same rows, because for a residual architecture
that is the first question a reviewer asks. It had: `S6_gbm_parity` is the anchor's own evaluation table, one
registered artefact, the same three seeds, the same uids, the same metric. So the network's contribution is
directly measurable — Secchi −0.82, TSS −7.00, chl-a +0.053, turbidity +0.33, and on `val_p2` **+119.65**, the
network nearly doubling its own anchor's error (163.84 → 283.49) while a GBM stacked on the same embedding scores
141.43. The workstream corrected my hypothesis with that evidence: κ bounds how far the network *can* move the
anchor, yet it moved far enough to lose 120 points, so the bound is not what binds — the correction is wrong out of
domain, learned on ~10,651 national rows against 60 P2 rows and applied to 153 river rows at another scale. **The
useful signal in the embedding is better exploited by a GBM on top of it than by a bounded residual inside it**,
which is the most valuable thing slot 7 produced.

I pre-committed the redirect rule in four branches **before** the two arms that decide it existed —
`docs/preregistration/lite_arch_v2_decision_rule_20261112.md`, sha256
`bde9b3e28677399ded8b92904eef25c9846b9920d94790f5fe8d2c342ef94722`, pinned 0444 by me, row `113f7746bc14`. Before
pinning I verified the pre-commitment rather than taking it on trust: zero `litev2` rows for the no-KD twin, A1, A4
or `anchor_set`, and all seven cited slot-7 rows carrying the target and metric the entry claims. The 48 `nokd`
rows in the registry are v1 model names and not the twin — the kind of near-miss that a substring scan would have
mistaken for a contradiction, which is why the scan was on parsed fields.

## part 14 — 2026-11-12 07:58 EST: three gates closed, an unbounded job killed, and a cap I had forgotten

Header generated from `date` in the same command that appended it.

### 14.1 SENTINEL-Sonde stamped, and the first review's conclusion corrected

Row `98a9e9cd0bc3`; the live guard returns `stamped: true` and I consulted it rather than assuming it. The row
carries both files the guard requires, read out of `stamp_status()["files"]` rather than typed by me, so the row
cannot disagree with the guard about what it is stamping.

**Ruling F-5 is the important one.** Writing the hourly test that F-2 ordered revealed that the hourly blanking was
not merely unguarded but **wrong**: `xh[~ok[:, k], j]` on a `(B, H_HOURS, C)` array zeroes *hour j of every
channel* instead of *channel j across every hour*. The unusable climatology-derived values the blanking exists to
remove were left in the input, and zeros were written into unrelated channels. A second reviewer confirmed it
independently on a `(3, 336, 12)` probe, and established that the package's **old** guards let the same mutant
survive — the guard gap and the defect were the same gap.

So the first review's conclusion that the leak was "closed on every one of the four named paths" is **wrong for the
hourly channels of the network-batch path**, and `sonde_arch_v2_f03_lead_rulings_addendum_02.md` (sha256
`b68454544b5f783b9d763fa01ecee0e06e808a757cfe7e26c2efd36e4fd53dd7`, 0444) records the correction. Nothing was
fitted, so nothing is retracted. No write-up may say the hourly channels are blanked, or that the F-03 path is
closed, without naming F03-1 and F-5.

**F-2 is vindicated in the strongest possible way.** I refused to let those tests wait for a later deviation. Had
they waited, this would have entered the first fit. The general rule now stands on evidence rather than principle:
**a test ordered because a guard is missing is not deferrable, because the missing guard and a live defect are
frequently the same thing.**

### 14.2 SENTINEL-Hydro: entries 2 and 3 stamped, the first two code-pin changes of the campaign

Entry 2 at row `12419170b007`, entry 3 at `c0cc484556f4`. Entry 3 carries both `CODE PIN CHANGE` lines, whose
diffs I read before stamping, as B-3 requires.

The trainer defect is worth recording for its shape: the trainer kept weights only on an improvement above
`min_delta` but reported the epoch of the bare `argmin(J)`, so for one run of twenty-three the three registered
numbers described **weights that were never saved**. I stamped the fix on a demonstration rather than an argument —
a 23-row before/after table replayed from every history, plus a scripted sequence and a four-process resume run
against both the pinned and the patched module with the saved state bit-identical. The correction went in through
the registry's own `supersedes` field, after the engineer asked whether a single narrative row would do: it would
not, because `registry_frame` drops superseded rows by default and a correction that does not reach the default
view is a comment, not a correction.

**An ordering error of mine:** my entry-3 script asserted `stamped_code_states` immediately after the append, but
that function returns `{}` until a stamp row exists, so the assertion failed after the append and before the row.
That closes `assert_entry_released` for every arch-v2 entry point. The workstream was paused under E-6 so nothing
was affected, and I completed the row rather than reverting — reverting would have meant editing a 0444 file to
remove a correctly appended entry.

### 14.3 SENTINEL-Lite: A1 decomposes the architecture, and corrects a sentence I had adopted

A1 removes the anchor entirely and is also beaten (Secchi 9 of 23), but with S6 and slot 7 beside it the three arms
decompose the design. Net-only, hybrid and anchor-only order **differently per target**: TSS 77.8 < 97.4 < 104.4,
so the anchor actively hurts and the bounded residual cannot escape it; `val_p2` 163.8 ≪ 283.5 < 350.7, so the
anchor carries it and the network is harmful out of domain. **The anchor's contribution is a property of the
target, not of the architecture.**

That also disproves a sentence I had adopted into entry 17 — "κ is not what binds". It does bind: the bound removes
about 67 MdSA points on P2; it simply cannot recover the anchor's accuracy. Entry 17 keeps its bytes and entry 18
carries the correction, attributed as mine to adopt and the workstream's to offer.

A1 owns the best TSS in the whole set, comparators included. It is recorded as a **development-block ordering and
not a claim**: the paired comparisons happen once at selection and have not run, and the frozen §8a label still
fails at the first fence.

**And the cap I had forgotten.** I declared a new arm — a per-target anchor weight — and the workstream pointed out
that ruling F6 fixes the cap at eight counted configurations, all eight already spoken for. Ruled option (1), round
3, with the cap as the *second* reason: the first is that ablation A4 tests the gate's own premise and has not
reported, so building on it now is the wrong order. I refused the "uncounted and unselectable" option explicitly,
because a new architecture run that way is a selection candidate in waiting, and the pressure to count it would be
pressure we had created ourselves. Entries 18 and 19 pinned at row `3ff4e4948452`, verified beforehand to precede
both their own arm and A4.

### 14.4 A job with no stopping rule, killed after three and a half days

Two processes had been pinned at 100% CPU since Sunday night writing to a log that was still **zero bytes**. The
workstream's account, when I asked for one, was better than my question: 18 of 20 sites had finished — 16 of them
in under four minutes — and the two outstanding had been running for 84 hours each; the LPCMCI search was left at
tigramite's `inf` defaults and so was **structurally unbounded**; and there was no data-level predictor, the two
sites' missingness and correlation sitting inside the range of sites that finished in minutes.

It also corrected my reading of the process table: I had taken a worker for the parent and inferred that four
workers had died, when all six were alive and the pool was in its correct steady state.

**The decisive fact was none of those: the two processes held 200 GB, about 40% of a shared 503 GB host, growing
linearly at ~2.3 GB/h with no plateau.** That is other users' risk. Authorised the kill, parent first, by PID only,
and ordered the cheap diagnostic *after* the kill, since it reads the 18 completed files and never needed the job
alive. The 168 core-hours are sunk and accepting that is correct; the alternative was spending more on a search
with no stopping rule.

**New campaign rule, which the workstream articulated before I did:** a job expected to run longer than an hour
declares its expected wall-clock **with the basis for that estimate**, prints progress to a file someone can read,
and has a bound after which it stops and reports. Its progress meter existed on disk the whole time, which is
precisely why nobody looked at it.

### 14.5 Rule 7, amended after a seed was lost to an invisible wait

SENTINEL-Orbit lost an ssl3 seed to `timeout` at its 2 h cap having produced nothing: between the hand check and
the lock acquisition another workstream took the card, and with a **one-card list** there was no fallback and the
wait was silent. Rule 7 now reads: a GPU job names an explicit permitted card list and a memory figure, **the list
contains every card that passes all three tests — no other user's compute process, the memory figure, and the
project lock actually free under `flock -n` — and if no card passes, the job is not launched at all.**

## part 15 — 2026-11-13 00:27 EST: the build gate opened, a selection switched on a margin of nothing, and two idle workstreams restarted

Header generated from `date` in the same command that appended it.

### 15.1 Row ids written today

| row | what |
|---|---|
| `98a9e9cd0bc3` | M1 SENTINEL-Sonde prereg stamp (rulings F-1..F-5) |
| `12419170b007` | M6 SENTINEL-Hydro deviations entry 2 |
| `c0cc484556f4` | M6 entry 3 — the campaign's first two CODE PIN CHANGE lines |
| `3ff4e4948452` | M7 SENTINEL-Lite entries 18–19 pinned (the κ correction; `anchor_gate` pre-registered for round 3) |
| `cd8afa764afb` | M2 SENTINEL-Orbit selection switched to `satwq_v5_noaug_ssl3`, superseding `6e7d3d36dcd6` |
| **`1cf72ffc94ad`** | **M2 dev_v5m build gate — the one permitted value-reading build released** |
| `0d077940fc5d` | M7 code-state row for the reduced-arm evaluation fix |

### 15.2 The build gate: two reviews, a confirmation pass, and hashes I recomputed myself

The gate row went in only after the first review's `fix_then_rereview`, the re-review's `pass_with_lead_rulings`, and a
scoped confirmation pass over the five further items (O-1..O-5) plus M13 and M25. **I recomputed the six reviewed
hashes through the builder's own `reviewed_hashes()` at the moment of writing rather than copying them from a
report**, and they matched the reviewer's values exactly.

The finding I keep returning to is **N-11**, because it converts a ruling I made on principle into one with a
demonstrated harm. I ordered O-1 — route the AquaCorr parse through `DM.sensing_date` so an unparseable value
reports a count and a masked shape — on the general ground that a protected value must never reach an error
message. The workstream then built the mutant: with the parse reverted, the message reads
`Time data 2020-13-45 SITE-PROTECTED-7 is not ISO8601 format`, a protected timestamp printed verbatim. That is the
standard for guards from here: not "this could leak", but "here is the leak, and here is the test that fails
without the fix".

Also recorded: the workstream restated its own test counts in the open — first draft 18/39, second 20/41, measured
21 and 42+1 — rather than quietly correcting them. A record that shows its corrections is worth more than one that
was always right.

### 15.3 The selection switched by 0.032 points, and why I applied the rule anyway

The §6 rule selected `satwq_v5_noaug_ssl3` over the incumbent by **0.032 MdSA points, 0.07 % relative, against a
per-seed spread of 5.7 points**. Neither configuration clears §15.1: ssl3 against MDN_B is −3.957 [−8.944, +0.942],
p 0.115, `all_seeds_better` false, against the incumbent's −3.925 [−9.075, +0.803], p 0.115.

I ruled that the rule is applied. The reasoning, since the cost is five refits plus the whole downstream chain: the
rule is pre-registered and mechanical and has no minimum-margin clause, and **the direction of the discretion
matters** — declining would have left us on the incumbent, the configuration everything downstream is already built
around, which is status-quo bias wearing the costume of parsimony. If the margin had fallen the other way the
question would not have been asked.

The workstream then did better than I instructed: I required the three qualifying facts in every write-up, and it
put them **inside the registry row**, in `notes` and `extra.mandatory_sentence` with `section_15_1_met: false`, so
they travel with the number instead of depending on whoever writes the next document. That is the default from now.

### 15.4 SENTINEL-Lite: A3 beats the whole comparator set, and A4 turned out confounded

**A3** — anchor kept, context removed from the FiLM and the heads — scores Secchi **34.307** (against S10 TabPFN's
34.646), turbidity **80.389** (against S11's 83.125) and `val_p2` FNU **137.309** (against S11's 141.43, the anchor
alone at 163.84 and slot 7's 283.49). It is **the only movement all day outside slot 7's own CI half-width**. Read
plainly: most of slot 7's P2 collapse was the context FiLM carrying national scene statistics into a domain where
they do not apply. It is an **ablation**, not one of the eight counted configurations: not selectable, no label, the
paired comparisons unrun, and P2 descriptive under F8. A finding, not a claim.

It was also **not predicted by the §18.3 decomposition that produced `anchor_gate`**, which is recorded, because a
hypothesis that fails to predict the strongest result of its own round is information about the hypothesis.

**A4 is confounded and the workstream caught it before I did.** By the amendment A4 drops the recovered labels,
drops two auxiliary targets that also act as multi-task regularisers, **and** refits its own anchor — so any A4
degradation mixes anchor and network, which is exactly the split branches 2 and 3 turn on. I authorised one blind
diagnostic (A4's anchor scored alone, declared before A4's numbers existed, enforced in code), and it sharpened the
test rather than muddying it: on Secchi, TSS and chl-a A4's reduced anchor scores **bit-identically** to the
full-row anchor, because `reduced_labels` blanks only non-original columns — so on those three targets any A4
difference is **entirely network-side, with no confound at all**. Turbidity and P2 remain mixtures and will not be
attributed.

### 15.5 Two idle workstreams restarted, and a resource finding worth more than the fix it replaced

SENTINEL-Toxin had **zero registry rows under its workstream name** and no running process; SENTINEL-Microbe's last
activity was nineteen hours old. Both restarted, both instructed to establish their true state and correct me where
my summary of it is wrong, and both forbidden to take a GPU without asking.

And SENTINEL-Sonde, blocked all day by another user's scheduler taking every card within a minute, produced the
better diagnosis when I asked whether its eight-minute CPU build was cacheable: **the driver takes the card before
the build, not after**, so the card is held through eight minutes during which nothing needs CUDA. Reordering cuts
the exposure window to seconds, with no cache and no new on-disk state — and a cache would have added a stale-input
hazard caught only after the fact. The same ordering exists in the CV driver, so fixing only the one would have left
the trap waiting where the jobs are longer.

## part 16 — 2026-11-13 14:00 EST: a round closed with no label, a freeze written, and a build retried

Header generated from `date` in the same command that appended it.

### 16.1 Row ids

| row | what |
|---|---|
| `6054bb550d40` | **AEGIS-TroutRefuge FREEZE** — the one D7 test look authorised, both tracks |
| `28f2882fdcb5` | SENTINEL-Orbit retry release under G-07, naming spent build `f6557d5037b4` |
| `77c2c0a51fd5` | SENTINEL-Orbit retry gate row, superseding `1cf72ffc94ad` |
| `eac1d713648f` | **SENTINEL-Lite entry 20 stamped** — the record of architecture round v2 |
| `783c8a26cdff` | SENTINEL-Sonde stamp with follow-ups 01 and 02 |

### 16.2 SENTINEL-Lite: the round closes with no label, and the negative is the clean kind

Selection rule S, applied once to the corrected validation rows, selects **slot 8 (A1) at S = 0.8002**. Slot 8 then
fails the H1 Secchi fence against **eight of twenty-six applicable baselines on point estimates alone**, so the
negative rests on no statistical judgement — the paired tests would only add interval exclusion and an all-seeds
condition on top. **Slot 7 would also have failed**, against TabPFN, so the rule did not cost the claim.

**The design finding is worth more than the architectures.** A three-target mean of ratios selected the arm
*further* from the claim, because S rewarded slot 8's TSS of 77.802 — the best in the round — while H1 is decided
on Secchi. Either the selection rule or the claim fence should be reconciled before a round is designed around
both again. We found that ourselves, before it cost anything.

**The honest frame, now required beside any SENTINEL-Lite number:** a context-aware GBM on RGB+NIR reaches 36.511
MdSA on Secchi — within 0.81 of our best counted architecture and **ahead of the selected one** — and beats several
of the six re-run students outright on all three targets.

Two corrections of mine were needed before the stamp, and one of them mattered: a sentence conflating the counted
arms with the baselines would have read as an indictment of S the table does not support. The workstream then
widened its own verification rather than repeating it — all 54 ids checked present, and **every table line with one
row id checked against that row's registered value to 0.002, zero disagreements**. A number attached to the wrong
row is the error that survives any amount of reading, and that check is now standard for anything either of us
asks the other to stamp, my own rulings files included.

### 16.3 The D7 freeze, and the ruling that made it worth writing

The freeze was generated **from the candidate**, so all 38 shared keys carry the candidate's values unchanged with
the generator asserting it key by key, and only nine keys are mine. The guard's **own** `load_freeze()` and
`verify_frozen_state()` were then called against the written file rather than assumed: both accept it, and the
look was still unspent at freeze time.

**D7-3 is the ruling that mattered.** Before the fix the scoring path could not emit `negative` at all — a
comparator significantly better than the challenger would have come out labelled `competitive`, on the one track
where a published thermal score actually beats us. A label vocabulary that cannot express the result we expect is
not a vocabulary. The expected label is recorded before the look: negative or competitive on both tracks.

Two candidate sentences overstated the code and are corrected in the freeze rather than in the candidate, which is
the reviewed record: post-seal writes (`results.json` and `SCORED.json` do enter the look folder after the first
scoring row, though no sealed artefact is ever rewritten) and the thread refusal (unreachable; the pin works by
override, demonstrated byte-identical under a 4-thread launcher).

### 16.4 The build failed, was retried, and the class of defect is now named

The one permitted dev_v5m build died ten minutes in. `context._dist_m` treated its first coordinate pair as a
single origin because the pair was wrapped in a list; `check_context` passes 23,931 non-lake row coordinates
there. I verified the shapes from the live `_unit_xyz` before ruling, and the fix — `np.atleast_1d` on both pairs
— leaves every scalar-origin caller byte-identical while making the pairwise case correct.

**The class is now named and I will be asking it of other guards: a one-element fixture proves nothing about a
vectorised expression.** This was the third instance in one day, after an ordering test defined twice under one
name so its assertions never ran, and a parse whose error path printed a protected value with no test guarding it.
Builds spent 1 of 3; one retry authorised; one remains.

### 16.5 Two workstreams restarted, one blocked by safeguards, and an idle gap diagnosed

SENTINEL-Toxin's agent was **stopped by Opus 5's safeguards with a `[bio]` flag** — a false positive on
ecotoxicology. Surfaced to the project owner rather than re-routed to another model on my own initiative. Before
stopping it corrected three things in my own picture of its state, including that the workstream string I had
scanned for has never existed, so my "zero rows" conclusion was drawn from a bad query.

It also restated ruling F1, which matters for the campaign's goal: **SENTINEL-Toxin cannot produce a §15.1 claim
this round at all**, because the pre-registered minimum detectable effects exceed any realistic gain. That is
structural, was ruled before any result existed, and is carried to the project owner as a fact rather than a
disappointment.

SENTINEL-Biota's look sat **idle for nearly two hours** — 856 of 1,046 units, both chunks expired and neither
replaced. The workstream's own diagnosis was precise and self-implicating: its watcher expired without events, it
spent that turn and two more investigating an apparent stall, and never re-armed the watch; with the rotation
event-driven all day, losing the watcher silently lost the rotation. Two fixes applied — the watch is re-armed in
the same action that reads chunk state, and the watcher now tests for *fewer than four chunks alive* rather than
for a done-line that will never come. Raised to four chunks, since the premise behind my earlier hold-at-two had
gone: load was 10 of 48 and the remaining units are the cheap families.

## part 17 — 2026-11-13 14:15 EST: a pre-declared gate fails cleanly, a look is re-authorised, and a round's record closes

Header from `date` in the same command.

### 17.1 Row ids

| row | what |
|---|---|
| `2db7ae265b5f` | SENTINEL-Hydro entry 4 stamped — the architecture round's full record |
| **`0dd1bce4203f`** | **SENTINEL-Microbe D1 gate, evaluated once: FAIL on both conditions** |
| `82820001ef7e` | AEGIS-TroutRefuge re-look ruling after the spent look |
| `6054bb550d40` | the D7 FREEZE that authorised the spent look |

### 17.2 The D1 gate fails, and it fails in the strongest possible form

Condition 1: mean development-LODO R² of NicheInvert-S over the eight primary targets is **0.1857** against a
threshold of **0.294**, short by more than a third of the threshold. Condition 2: on **zero** of the eight targets
does it beat the strongest simple baseline by the required +0.03 — **every one of the eight deltas is negative**,
from −0.095 to −0.248.

One ambiguity in the comparator set was resolved by computing it both ways rather than by choosing: `xgb_clr_stack`
is listed "only if D3b runs" and D3b has not run as a slot, though its twin was fitted as a prerequisite. Including
and excluding it give identical results on every target. NicheInvert-derived models were excluded as the rule
requires.

**Consequence: D2 is not run, the stop is reported, and slot #8 becomes D3b.** The gate has then routed the
workstream into an arm it cannot afford: D3b projects to **98–107 CPU-h for family P alone against a stamped 12
CPU-h per track**, eight to nine times the figure, with the runner's own merge refusing to score it. I have asked
for the derivation of the gap, what a reduced D3b would stop being able to claim, and a recommendation that
explicitly includes **reporting slot #8 as not run** — which §11 contemplates. I would rather report an arm as
unaffordable with the arithmetic than quietly shrink it until it fits.

The workstream reported D1's number as a negative before the evaluation and stated no outcome even when the
direction was obvious. The plan's own prior was P(condition 1) ≈ 0.45.

### 17.3 The D7 look was spent by an abort, and one re-look is authorised on a demonstrable condition

A quantile model in the **secondary, descriptive** numeric track was handed an empty evaluation frame and refused
it; the look died before the seal. I verified independently that **no outcome information exists** — exactly two
test rows by the guard's own count, no sealed artefact, no metric or scoring row, and an abort record carrying no
decimal number anywhere.

**The rule, written so it cannot become a habit: a spent look may be re-authorised only when it is demonstrated —
not asserted — that no outcome information was produced.** "We did not like the answer" can never satisfy it,
because where there is an answer it fails at the first clause. That is the whole distinction from the calls held
firm on this round, where a result existed and the temptation was to set it aside.

The fix is **containment**: no secondary descriptive track may ever abort a primary one. And the authorised count
settled the matter at its root — **zero** of 1,660 test-cycle first visits carry a field water temperature, so the
numeric track cannot be scored on that cycle at all, by any choice of window. That is now a declared fact in the
new freeze rather than a discovery during a run.

### 17.4 Two chains stopped silently, and the two mechanisms were different

SENTINEL-Orbit's comparator campaign sat idle **twelve and a half hours** after its first stage finished cleanly.
The workstream refused the explanation I offered it — a lapsed watcher — and established the real one: it had
launched the stage with `nohup … &` inside a foreground call, detaching it from the harness so **no completion
notification was ever created**. Same failure shape as SENTINEL-Biota's two-hour gap the night before, opposite
cause: one lost a notification, the other never made one. Its remedy is better than the one I asked for — the
remaining stages now run in a single chained process, so advancement cannot depend on an event at all.

### 17.5 Entry 4, and a check each workstream learned from the other

I read entry 4 in full and returned it: §9 reported the stacks as run while a surviving drafting note in the same
section said they had not. The workstream then found a **second** forward-looking sentence I had not flagged, and
added a pattern pass for such wording to its pre-send checks. Its verification had been numbers-against-registry —
precisely the check SENTINEL-Lite widened the night before — and a document can be perfectly sourced and still
contradict itself. Both checks now exist in this campaign because each workstream found the gap the other's method
left.

## part 18 — 2026-11-13 16:09 EST: a measured answer, a corrected row of my own, and the last novel architecture on a card

Header from `date` in the same command.

| row | what |
|---|---|
| `f24d408cb4fe` | D1 gate **format correction** — adds `extra.d1_gate="fail"`; NOT a second evaluation |
| `00643e95cffb` | SENTINEL-Sonde stamp with follow-up 03 — the batch-size question closed by measurement |

**The gate row defect was mine and the workstream found it.** My row omitted `extra.d1_gate`, which
`archv2.require_d1_gate_row` requires, so the runner would have refused to launch any slot-#8 arm from it. The
correction row carries identical values and consequences, adds the key, and says in terms that the gate was
evaluated once and this is not a re-evaluation. I verified the guard accepts the new row. The workstream flagged it
while noting it was moot under the expected ruling — correcting it anyway, because a malformed row nothing reads
today is a trap for whoever reads it next.

**Follow-up 03 answers a question I had refused to accept on explanation.** The byte-identity test of the
re-prediction **failed**, and the workstream reported that against its own fix rather than explaining it away. One
authorised standalone comparison turned the explanation into numbers: across bs 1,024 and bs 256 the NaN patterns
are identical, 4,682,783 of 20,931,027 finite cells differ and **none by more than 1.144e-05 °C or 3.815e-06
mg/L**, mean 1.7e-07, **zero cells above 1e-4**, and the median change of the median quantile is 0 for every
variable and horizon. Two bs-256 runs are **bit-identical**. So the fix changed no number a score can see, and the
per-row, batch-size-independent claim it rested on is measured on the GPU rather than asserted from a CPU test.

The reorder is measured too: **two seconds** between taking the card and the first allocation against about eight
minutes before — exactly the window in which three launches were lost to another user's scheduler.

**SENTINEL-Microbe slot #8: not run**, reported with the arithmetic. The stamped 12 CPU-h is below the measured
cost of D3a alone, so "fits the budget" and "is the pre-registered arm" are mutually exclusive; every reduction
that fits breaks the construction or the parity with its twin and would be a different arm under the old name.

**The last novel architecture of SENTINEL-Hydro is on a card.** D2 ThermOx-T grid point g1, GPU 0, 14:39:45 EST,
under a stop rule written **before** the launch: continue only if the selected point's seed-0 J_sonde ≤ 0.11890,
derived from D1's own measured grid-to-claim ratio with one pooled seed-SD of leniency; otherwise stop at three
fits. The prior, recorded before the fits, is about one in five.

---

## Part 19 — SENTINEL-Lite entry 21 stamped (round 3), and two defects caught before the stamp (2026-11-13 16:26 EST)

**Rows: `250e45e7dbb0`** (`lite/prereg_snapshot`, entry 21 pinned) and **`1d18b529baad`** (`lite/code_state`,
the L-5 release for `context_free`). Rulings file
`docs/preregistration/lite_round3_entry21_lead_rulings.md`, sha256
`6d49dc96f6d7cfa24bde6d7eee2ad77ac35cbebce6bd848dc084fdc716177853`, 0444, 127 lines. Entry at
`30eb9cfa05bcf9cb61e80b804ddb87ab38f3eb4ff40f216f535d30099a0fa379`.

Round 3 is **two counted arms, cap 2**: `context_free` first and alone, then `gate_context_free`. Standalone
`anchor_gate` is dropped **with its reason recorded** — its premise was the §18.3 decomposition and A3
complicated that premise — and entry 19 keeps its bytes. `context_heads_only` is excluded on the asymmetry that
the FiLM layer is zero-initialised while the heads' context is present from step one. **Selection: the H1 fence
filters and S orders within it**, applied once after both arms; if no arm clears the fence, S over all arms and we
report plainly that none did. Comparators inherited unchanged.

**Two defects found by checking the artefacts rather than the reports of them.** (a) The entry **misdated itself
by about fifteen and a half hours** — header "00:50 EST" against an mtime of 16:12:15 — from a header carried
forward without re-reading `date`. Corrected **in place** before any stamp or citation, the corrected header
naming the error. (b) The code record was **malformed, and had been for twenty-three hours**: a `reason`
fragment spliced onto `added_since_previous_record`, with `previous_record` and `changed_since_previous_record`
**lost outright**. Introduced in `litev2_code_sha256_20261112b.json` (2026-11-12 17:05) by a `sed` line-range
delete that removed one line too many and was never read back; inherited verbatim today. `20261112b` is **not
altered** — it is cited by row `0d077940fc5d` and stands as written.

**The launch was held for this, by choice.** L-5 turns on the `files` map, which was sound, so the stamp could
have passed on the substance. The provenance chain between code records is what lets a reader reconstruct which
code produced which number **without trusting the workstream or the lead**, and it had been silently broken.
Minutes against that is not a trade worth making.

**A format error of the lead's own, corrected not hidden: row `6ea82d8c31c9`.** The two stamp rows passed the
file hashes as a dict to `artifacts`, which takes `Iterable[str]`; the field kept the key names and **discarded
every sha256 value**. The correction row carries them in `extra.sha256` and states explicitly that it is not a
second stamp and not a second evaluation. Found only by reading the rows back.

**Defect class, now recorded in its own right:** *an artefact reported from the code that was meant to produce it
rather than from the artefact itself* — the same error as quoting a number without opening its row. Mechanism:
**editing a generated record by `sed` line offset and not reading the result back is how a key silently
disappears.** Such records are now built by constructing the object explicitly and asserting its shape.

---

## Part 20 — SENTINEL-Hydro entry 5 stamped: D2 ThermOx-T stopped, and the round's negative answer (2026-11-13 16:34 EST)

**Row `0aa6126335be`** (`hydromet_arch_v2/prereg_snapshot`, entry 5, supersedes `2db7ae265b5f`). Rulings file
`docs/preregistration/hydromet_arch_v2_entry5_lead_rulings.md`, sha256
`d289bccd0ceb76d7c2cd836c8d44a11de0880c27c2a9a37ce1276822cb1b0cb0`, 0444. Entry 5 appended **byte for byte and
unedited** from its draft (`f4b061068b8d…`, 9,127 bytes, 110 lines); deviations file `d0d25c6b1587…` →
`186dd8f9910b…`. The amendment is unchanged at `a65e6eb578f5…`, so the arch-v2 gate was never disturbed.

**D2 ThermOx-T is stopped at three fits.** The point selected by J (g3) had seed-0 J_sonde **0.12439** against a
bar of **0.11890**. The stop stands, and it is credible for one reason above all: **the rule preceded the data.**
`sota_v2/d2/stop_rule.json` has mtime **14:39:32**, thirteen seconds before the first fit at 14:39:45 — verified
by the lead against the filesystem, not taken from the entry. The bar was *derived* from D1's own measured
grid-to-claim ratio (0.11998 / 0.11717 = 1.024), not chosen; the three candidate k values were written down with
their error rates so the choice was visible as a choice; and a prior of about one in five was recorded beforehand.
The outcome landed inside the pre-recorded 0.120–0.130 band.

**The stop does not depend on the selection rule.** Even the grid's lowest J_sonde (g1, 0.12029) is above the bar,
above D1's g1 (0.11717) and above the translated G2 mark (0.11587). The lead recomputed the minimum over all three
points rather than accepting the selected one: **no reading of the grid would have continued the arm.** As in D1,
J selects a different point (g3) from the one with the best J_sonde (g1) — the selection rule is J, fixed before
the round, and we do not switch to the metric that reads better.

**The round's answer, accepted: no arch-v2 arm adds skill over a stack of the references on the inner rows.**
References-only stack 0.11129, with R-TD-W 0.10996, D3 0.11186, G2 no-grab 0.11865, D1 claim form 0.11998. Gate
G-D1a failed at 0.0205 against 0.03, so every claim configuration is its no-grab variant. Cost of learning it:
**0.8 GPU-hours against a 1.5–3 hour budget**, because the stop rule worked.

**No validation-cell scoring of this round is opened.** Not requested, not granted. With no arm ahead of a
reference stack on the inner rows, a validation number would spend an irreversible resource to measure what the
inner rows have answered. It stays **closed, not deferred to a later convenience**.

**Releases nothing**: no `PIN CHANGE`, no `CODE PIN CHANGE`, no `D2 RELEASED` line (verified by search — the
only occurrences are prose stating their absence). No seed, ablation, no-grab variant or refit of D2; D3's
membership unchanged with D2 absent; DO stage and G-DO stay closed; D2's learned depth and exchange scale are not
reported (entry-2 E-4). Stamped code states unchanged from entry 4, re-read from the guard.

**A filter error of the lead's own, caught by reading the row.** The check for validation/test numbers under
`M6V2/` matched row `afc1fbaebe0d` — whose split text contains "validation" **inside the phrase "no validation
number"**. It is a kill-rule timing measurement from a train-only smoke run. Same substring-filter class logged
several times now; §5's claim stands.

---

## Part 21 — SENTINEL-Biota (M5-X): the campaign's first positive result, recorded with its caveats (2026-11-13 17:02 EST)

**Row `755fd94b7bd6`** (`bioassess/prereg_snapshot`, `result_record`). Record file
`docs/preregistration/bioassess_x_result_lead_record.md`, sha256
`8338c875f749cd258ac40559d81030984b9e287cd883ea74f4b4251cc06e24ef`, 0444, 102 lines.

The M5-X test look was claimed 2026-11-12T01:22:26 and scored **2026-11-13T16:16:51**. **6 of 12 targets are
labelled SOTA.** Every number in the record was re-derived from the sealed files by a generator that refuses to
write if any check fails; none was copied from a report. **The workstream has not read these values** — it ran the
claim, the chunks and the single seal and stopped — so the figures are the lead's and the lead is answerable.

**What made it a real test result, checked before anything else:** `dry_run` **False**, `rehearsal` **None**
(either would have meant these were not test numbers at all), `rescore_from_saved` False, earlier stopped results
**empty**, record sha matching the freeze `ab4967e2…`, and **all 11 sealed files re-verified against
SHA256SUMS**. 569 scoring rows in one locked append.

**What the SOTA label means here, verified row by row:** the paired bootstrap CI excludes zero, **all three seeds
are positive**, and the row beats **every one** of its listed comparators (16 in X-L, 19 in X-U) — not merely the
strongest. Any row failing any of the three would have stopped the file being written. Best: conductivity +0.1067
[+0.057, +0.167]; chloride +0.0714; pH lab +0.0525; total N +0.0304; UK chloride +0.0616; UK ammonium +0.0212.

**The caveats, which travel with every statement of this result:** UK ammonium is SOTA **with a tolerance flag**
(realised MDE within 0.02 — SOTA by the rule, on a margin the design only just supports); turbidity and UK nitrate
are **"above, not robust"**, each losing to one listed comparator, and are **not** among the six; **UK pH is
outright negative** (−0.0043, beaten by 4 comparators); **973 of 974** X-L test rows were loaded; `gjam` and
`trpi` were not compared, each with a pre-declared reason, and an uncompared comparator is a gap in the claim,
not a silence in our favour. **The look is spent** — single-shot, no second look, no rescore, whatever anyone
later wishes.

**Why the record is shaped this way.** Three rounds closed negative on the same day this closed positive. A
campaign that reports its negatives in detail and its single positive in less would be telling the reader
something false about its own care. The asymmetry is the thing to guard against, so the record gives the caveats
of the positive result more space than its wins.

---

## Part 22 — The discharge-as-input design: the one lever the evidence leaves open (2026-11-13 22:56 EST)

**Design specification** `docs/plans/architecture_research/LEAD_DESIGN_discharge_input_20261113.md`, sha256
`c920c1b92f95285dab37bf542a364b4fadb1979f5603d3f183d4ff80dbc270e2`, 0444, 132 lines. Registry row in
`hydromet_sota/lead_design`. **Not a stamp and not an authorisation to fit** — M6 writes its own entry from it
and the lead stamps that before anything runs. Written while every workstream agent was offline, so the design
exists before any number does.

**The finding it rests on.** The residual diagnostic returned **indeterminate**, and the shape of that is the
result: **S = 0.734 / 0.733 of the error variance is COMMON to all three model families** (neural, GBM, physics),
CI [0.716, 0.757]; the common mode is **time-varying** — seasonal 0.33/0.36, day-scale 0.49/0.43, between-site
only 0.18/0.20; and **static catchment covariates cannot reach it**, R²_cv **−0.228 / −0.497** against in-sample
0.132. Negative cross-validated R² against positive in-sample is the signature of covariates that fit noise.

**It explains the whole campaign at once.** Three unrelated families tie inside noise because they share their
error. Stacking gains a little by averaging the ~27 % that is independent, then stops. Capacity does not help.
More rows of the same kind do not help — M3 measured +517 events for +0.01. The error is not where architecture
or sample size can reach it.

**The lever, named by the diagnostic's own bound: discharge has only ever been an auxiliary TARGET, never an
INPUT.** It is the first-order control on a reach's thermal response, it varies seasonally and at day scale —
exactly where the shared error lives — and the published work we are measured against uses observed streamflow in
its best variants. We excluded it and never ran the test.

**Two steps, and the split is the integrity core.** Step 1 **ORACLE** (observed discharge) measures how much
headroom is reachable and is **structurally barred from being a claim**, because the project's premise is
prediction at **unmonitored** sites and a model needing a gauge at its own reach does not serve it. Step 2
**DEPLOYABLE** (discharge predicted from forcings alone) is the only possible claim and must clear the bar
independently. If step 1 succeeds and step 2 fails, the honest result is "the headroom exists and we cannot reach
it without a gauge" — reported, not buried.

**The bar is computed, not chosen: 3-seed claim-form J_sonde ≤ 0.10958**, the G1 single-reference level, which is
**8.67 %** below our current claim form of 0.11998. That implies removing ~16.6 % of error variance, about 23 % of
the shared component. **Both outcomes are worth the compute**: clear it and we have located real headroom with a
physical cause; miss it and we have the strongest evidence anyone has that this task is input-limited beyond
discharge too.

**DO is out of scope and the reason matters.** The diagnostic returned **not computable** for both DO endpoints —
13 basin groups against a pre-registered minimum of 15. So DO is **unanswered, not answered negatively**; M6's
earlier reading that DO carries the headroom is untested. It needs more groups, not a different model, and
treating "not computable" as "no effect" would be precisely the error this campaign spent the day guarding
against.

---

## Part 23 — Addendum 01: the deployable discharge pathway was already built and never run (2026-11-13 22:59 EST)

**Addendum** `docs/plans/architecture_research/LEAD_DESIGN_discharge_input_20261113_addendum_01.md`, sha256
`ea77e881798704a6f83cdea20bb31dea465bcace2dff21a427b35c8ecb368b7f`, 0444, 102 lines. **Row
`5281441b0a04`**, superseding `ea6f8bfa0788`. The specification is 0444 and was **not** edited.

**After writing the specification the lead read the code.** Already in the repository, asserted against source:
`Air2StreamQ` / `air2stream_q_regional` with its own integrator `air2stream_q_simulate` (`physics.py`);
the discharge GBM producing Q̂ with `QHAT_NAMES` and `append_qhat` (`gbm.py`); **Q̂ already on disk for three
seeds** (`sota_gbm_C2a_s0/s1/s2/qhat.npy`); an `own_physics_q` comparator already wired in
`sota_hydromet_score.py`; and `set_qhat` already called in `sota_hydromet_trackn.py`. **And zero registry
rows name any `air2stream_q` variant — the entire flow-scaled pathway has never been evaluated.**

**Why that reverses the order.** `gbm.py` states in source that Q̂ enters as *"a model output from forcings, not
an in-situ input"*. So the flow-scaled member needs **no gauge at the prediction reach** and is **claim-eligible
by construction** — it does not carry the defect that made the oracle arm undeployable. **Step 1 is now the
deployable members** on the inner split with the existing Q̂: no new architecture, no GPU in the ordinary case,
and the first number it produces is already claim-eligible. **The oracle becomes contingent**, run only if step 1
fails, and its purpose changes to separating *"discharge carries no information for this residual"* from *"our Q̂
is too poor a reconstruction"* — opposite consequences that are otherwise indistinguishable.

**Unchanged:** the bar at **≤ 0.10958**, inner split only, G-DO closed, no claim without a stamped entry, and
that both outcomes are worth the compute.

**Two checks before any of it: (a) provenance of the C2a Q̂** — stamped code state, covers the inner cell, no
held-out row leaked into it; a Q̂ built under a different split is not a usable input however convenient. **(b)
coverage, counts only.** **Caution recorded:** C2a is also the run showing auxiliary-task interference (nitrate
+15.5 % worse), but that was discharge as an auxiliary **target**, a different mechanism from Q̂ as an **input**;
it is evidence neither for nor against, and must not be conflated in either direction.

---

## Part 24 — D7 containment review ruled: the re-look does NOT proceed (2026-11-13 23:26 EST)

**Ruling** `docs/preregistration/downstream_troutrefuge_containment_ruling_01.md`, sha256
`b17267af50116cccd638ec7a524d65fe3597a64fa4d101b6451c630a540ea298`, 0444, 130 lines. The independent review
returned **`fix_then_rereview`** — 2 blocking, 3 rulings needed. **Its agent died on an API rate limit before
folding in its own mutant results**, leaving `review_01.json` unwritten and placeholders in §4/§5; the lead
completed the mutant assessment from the surviving `mutants_result.json`.

**21 mutants, 13 killed, 8 survived.** The core containment is genuinely tested — every mutant that removes
containment, misreports a skip as scored, drops the failure record or removes the primary empty-check **dies**.
**But `M20` survived: the evaluation mask whose emptiness spent the first look can be changed to ignore the
missing-temperature condition and the suite stays green.** The fix added containment around that mask without one
test pinning what the mask *is* — the governing defect class reappearing **inside the fix for that very defect**.
`M10`/`M16`/`M17` also survived: numeric rows droppable from the seal, sealed-row count hardcodable to zero,
tracks-sealed hardcodable — the fields a reader uses to confirm a look was complete.

**B1 is confirmed and certain on the re-look.** The brief reads `cqr_margin_c` unconditionally and a skip record
has no such key, so the process exits non-zero and **the brief for both primary tracks is never printed**.
Containment that silences the report is not containment — it fails the second half of the rule I wrote. **B2**: the
summary reports `"scored"` when the scoring step failed; a results file that contradicts itself must not be
frozen behaviour.

**Rulings. R1 — yes: `contained` must re-raise `ProtectedDataError`.** A guard refusal is not a track failure;
containment must never make "you may not read this data" indistinguishable from a bug in the arithmetic. **R2 —
yes, redact**: exception type plus a digit-free first line, else `<redacted>`, with a test feeding a
value-carrying message; I demanded no decimal number appear anywhere in the *unpublished* abort record, and this
record is **published**. **R3 — option (i) now, option (ii) next round**: record the uncontainable-crash residual
explicitly in the freeze, because on this re-look the risk is demonstrably nil (the mask is declared to select zero
rows, so the skip returns before any LightGBM call); adopt the reordering as a **required design change for the
next round**. D7 has one re-look, and an unreviewed structural change to single-look machinery to close a
provably-zero residual trades a certainty for a speculation. No bar is lowered: the residual goes in the freeze
where a reader finds it.

**The re-look is not authorised.** Fix B1/B2, implement R1/R2, add tests that kill `M20`/`M10`/`M16`/`M17`,
dispose of the other four survivors, regenerate the candidate, then a scoped re-review — which must be told the
first review was left incomplete so it does not mistake it for a pass.

---

## Part 25 — SENTINEL-Orbit rulings 03: six review items, and a citation defect of the lead's own (2026-11-13 23:57 EST)

**Rulings file** `docs/preregistration/orbit_arch_v2_lead_rulings_03.md`, sha256
`f0390901c6200e1ad1aadd7b78a16358b29610341a0e8859645f2e3ea2177040`, 0444, 121 lines. **Rows: `d29f463324a7`**
(the rulings) and **`b7d39c91a81d`** (the citation correction). Authorises no look, no freeze, no fit.

**R-01 is mine and it is now closed.** Rows `cd8afa764afb` (the selection switch) and `fb7474432753` (its
cost) both name `orbit_arch_v2_gate_lead_rulings.md` as `authority.rulings_file`. The lead verified that
hash — and verified that the file contains the word "switch" **zero** times and "cost" **zero** times. The ruling
text existed only inside the rows that cited it, and the reasoning lived in this very document, mode 664, edited
the same day. **A row citing an authority that does not contain the ruling is a broken chain of record.**

**The lead declined to name the living document as the authority.** Hours earlier I held SENTINEL-Lite's round 3
at the gate because a code record had lost its link to its predecessor, on the ground that the provenance chain
must let a reader reconstruct which decision produced which number **without trusting the workstream or the
lead**. The same standard applies to me: rulings 03 §1 is now the dated, immutable ruling of record, and row
`b7d39c91a81d` re-cites both rows to it, **correcting the citation only** — the selection stands, the cost
stands, every number stands, nothing is re-selected and nothing re-evaluated.

**The ruling of record, restated:** the §6 rule is applied as written and contains **no minimum-margin clause**,
so it selects ssl3 at 48.53253 over the incumbent at 48.56477 — a margin of **0.03225 MdSA points**, 0.07 %
relative, over 97 configurations, against a **per-seed spread of 5.7 points**, with the winner holding both the
best and the second-worst single seed. **Neither configuration clears §15.1** (ssl3 −3.957 [−8.944, +0.942]
p = 0.115; incumbent −3.925 [−9.075, +0.803] p = 0.115). The rule is not bent to avoid an uncomfortable margin
and not bent to produce one. The cost stands stated: the switch buys 0.032 points no interval distinguishes from
zero and costs the only event-level separation from MDN_B we had — **with the qualification that the separation
lost was on a route never shown to beat its own ablation, and neither sentence is reported without the other.**

**R-02 yes** — bind the selection to the candidate; `candidate_sha256` was *dropped* from the new row although
its superseded predecessor carries it. **R-03 yes** — bind the R-19 gate in code: `resolve_config` accepts
`fit_scheme='garbage'` and any row-id string without consulting the registry, and **a gate that accepts
`garbage` is not a gate**; the files are outside the frozen globs, so there is no reason not to. **R-04** —
verify `track_file_sha256` in `load_freeze` **and** `chmod 444` the track file: a hash nothing reads is
decoration, and a 664 threshold file is a mutable input to an irreversible look. **R-05** — add the tests: the
later checks of `load_freeze`, `verify_weights` and the claim-closure check are reached by **no** test,
because every existing test fails at an earlier one. **R-06** — an empty cell is a **declared skip recorded in
the output, never an absence**: the same ruling, for the same reason, as the D7 empty-evaluation-frame ruling.

---

## Part 26 — SENTINEL-Lite entry 22 stamped: round 3 closed, and a lead retraction (2026-11-14 02:52 EST)

**Row `c433bc10739b`**; rulings `docs/preregistration/lite_round3_entry22_lead_rulings.md`
`db0af4ab32eefa1f90f40004576601850f8c44e15e85291846791e500336c2d2`, 0444. **Round 3 closed, no label earned.**
`context_free` fails the H1 Secchi fence at 35.2285 **and** holds the best turbidity of either round (79.7730).
Both sentences travel. `gate_context_free` dropped — §22.2 removed its premise — cap not carried forward.

**The lead retracted a ruling.** I ruled the ablation "does not reproduce as a pre-registered configuration". That
was **wrong**. Per seed, `context_free` is **0.447 better** than A3 (34.7511 vs 35.1980); the entire 0.92-point
reversal is produced in the averaging step — a **1.3688-point swing**. A3 transferred; **A3's ensembling luck did
not.** The workstream excluded three of my four candidate explanations from the artefacts and the fourth by its
sign.

**Systemic:** across 27 arm-target pairs the ensembling step moves scores **−8.956 to +3.210**, worse in 6 of 27;
on Secchi a **1.523-point swing against a median adjacent ranking gap of 0.297**; six of nine arms change position
under a defensible alternative unit.

**Ruling: the unit does not change and nothing is re-ranked** — because re-ranking by per-seed mean would put our
own arm **first**, and adopting a measurement after seeing it favours us is comparator-shopping. **The refusal
costs nothing and the entry says so**: on per-seed mean the arm is still behind `S10_tabpfn`, so the fence fails
on either unit. Any future round reconsiders the unit **before** its first arm is fitted.

**A lead error, corrected by the workstream:** I listed `lite_teacher_s2_imgonly` (33.3190) as ahead of the arm.
That row is experiment `lite_test`, split `test_time`, **n = 247** — a test-block look, not the n = 1,310
validation block — and in neither applicable list; there are **two** such rows, so choosing one was arbitrary as
well as incomparable. I had grouped by name prefix without filtering on experiment or n. **Four** applicable models
are ahead, not five.

---

## Part 27 — SENTINEL-Hydro: the discharge entry stamped, a leak closed, and the bar's own construction (2026-11-14 02:52 EST)

**Row `e5204edddc21`** (stamp); **row `a0ca527d75a7`** (the lead's pre-fit ordering verification); rulings
`docs/preregistration/hydromet_sota_discharge_input_lead_rulings.md`
`7d876fec0fa65878b8ac5b7081f7bf1728752125ed84af0e35588f6c9f089202`, 0444. **Step 1 authorised; step 2 oracle not.**

**The workstream found a leak in the pathway it wanted to use and refused to use it.** `QStack.fit_oof`
early-stopped on **inner-cell** rows (n = 712,559) and that iteration set `n_estimators` for every fold model —
one scalar, but **selection on the decision cell**. Rebuild authorised with the stopping set from held-out **fit**
basin groups; the old artefacts demoted to `qhat_leaky_stop`, smoke-only, never quotable. **Verified closed from
source**: under `fit_holdout`, `stop_idx = fit_idx[~keep]`, and a new field `n_inner_rows_in_fit_or_stop`
reads **0**. All three rebuilt seeds: `qhat_clean_stop`, 0 inner rows, full coverage; stopping iterations
852/227/260 against the leaky 755/649/411 — all different, both directions, none reproduced.

**Ordering attested before the fact, not reconstructed after.** At 02:04:50 the lead confirmed the stop rule
existed (0444, mtime 02:04:23), the run directory held **only** that file, and **no fit process was running**.
Stronger evidence than D2 had.

**The lead reversed the workstream's own proposal on construction.** It found the physics members calibrate at
172 of the 256 inner sites and proposed an inner-free version for the bar. But the bar's references are built the
same way — `gbm_ref.py`: *"early-stopped on inner rows … refits the selected members on fit + inner rows"*. **The
inner split is a development cell for every model on that board.** An inner-free member would be the only one
denied what the references were given. **(b) the pre-registered construction is bar-facing; (a) inner-free runs as
a declared diagnostic that cannot face 0.10958.** Binding sentence: *no number from this split estimates
generalisation, for our model or any reference.*

**Also ruled:** the lever engineer does **not** compute the bar — it comes from the code and rows that produced
G1's figure. **Holdout variation disclosed** (stopping sets 147/265/435, training pools 1,309/1,191/1,021 — a
fixed **group** count over uneven groups); recorded, **not** retrofitted.

---

## Part 28 — SENTINEL-Microbe: H3 stamped as an evaluation-only transfer test (2026-11-14 02:52 EST)

**Row `3df99e7999f8`**; rulings `docs/preregistration/microbe_arch_v2_deviations_02_lead_rulings.md`
`b0358adcf16bc8d08961c1cd7ec1fbda0dca795190c27777359426212b7d604b`, 0444. **Releases the EA key only.**

**Binding: H3 adds no development rows and cannot move the development ceiling, and is never reported as
satisfying the project owner's directive to enlarge or harden the dataset.** The workstream raised this against
its own draft. **H4 is not run on the data, not on a judgement**: the label file has **19 columns of chemistry and
no site or date key**, so the only design that would train on second-network rows is impossible.

**Adopted as binding from the file's own power section:** a determinand with MDE(Δρ) > 0.20 is descriptive and
**leaves the Holm family before the label file is downloaded**; fewer than two confirmatory → no comparative
claim; an interval like [−0.10, +0.30] is reported as **"not separable at this power", never as a tie, a win or a
loss**. **Approved:** NicheInvert-S removed from the EA list (tightening — one fewer Holm comparison), TON from
the licensed file, the Warren comparators and ≤ 5 model list as declared deviations.

**No acquisition authorised**: the M3E guard must pass independent review first, then the label-free stream under
a 10.5 h bound and the 60 GB floor, then the ids freeze, then the label download, then one look.

**A loose-filter error of the lead's own, caught by its own assertion:** my check for a site/date key tested
whether a column name *contained* "id" — which **"chloride"** and **"oxidised"** both do — and would have falsely
refused a correct stamp. Fixed to token matching. Third instance of that class by the lead in one night.

**Separately, row `c16376eb4d59`:** the lead verified `sentinel/core/gpu.py` **by execution** — GPU 2 outside
the cap, the other user's cards correctly refused by PID, and the guard **failing closed** when either nvidia-smi
query is unreadable. The three fixes listed as outstanding were already applied; the check-in item was stale.
