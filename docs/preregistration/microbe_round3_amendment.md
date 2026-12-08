# M3 SENTINEL-Microbe — round-3 amendment (also serves as architecture-v2 deviations file 04)

**Date:** 2026-12-07 (written after the lead's rulings `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md`, §A and
§B "M3 SENTINEL-Microbe").
**Author:** M3.
**Status: DRAFT.** Not in force until the lead writes a registry row with all of the following:
- experiment `microbe/prereg_snapshot`, workstream `M3-microbe`;
- `extra.written_by` = "lead";
- `extra.sha256` mapping `docs/preregistration/microbe_round3_amendment.md` to this file's sha256.

Once stamped, the file is set to 0444 and never edited. A correction goes in `microbe_round3_deviations_01.md`.

**Until the stamp exists:**
- no development or validation number on R3-A, on its ablations or on its new comparators;
- no England label;
- no R3-B acquisition.

**Releases.** None of the architecture-v2 guard keys. `sentinel/models/microbe/stamp.py` scans only the
`microbe_arch_v2_deviations_*.md` files and does not read this one. The R3-A entry points (§3.3) check this file's
stamp row directly.

---

## 0. What this file does, and what had been seen when it was written

**What it does.**
- Fixes **R3-A SeqShare-X** (§3): its label-free gates come first, then its development gate, its family on the
  existing England block, its comparators, its cap, its kill rules and its committed effect (rule A3).
- Records the **H3 tightenings** the lead approved, as arch-v2 deviations file 04 (§4):
  - the per-head strongest simple baseline frozen at the NEON freeze, WA-PLS and a classifier-genus Warren recipe
    join the England comparators;
  - **OQ8 is closed** on the published hyperparameters.
- Limits **R3-B** to licence and key checks (§5) and records **R3-C as NO-GO** (§6).
- Records the **NOW items**, which are not new arms (§7).

**What had been seen when it was written** (complete list).
- Development-LODO numbers of the arms that already exist (registry; plan §1–§2).
- Counts and metadata only for England, EMP and the external candidate networks.
- **No R3-A number of any kind exists:**
  - no code of R3-A exists;
  - the England read stream has not run;
  - no England label file is on disk;
  - the out-of-vocabulary (OOV) shares of the gates below have **not** been computed.
- **Disclosure.** The phase-1 plan (`docs/plans/round3/M3_round3_plan.md`, sha256 `ae7b9c42…c652`) contains
  counts-only MDE arithmetic for 22 and 33 clusters. It was written before rule A3 existed. The committed effect
  in §3.6 is set from field evidence, not from those figures.

**What it does not change.**
- The H-M3 and H-GEO hypotheses, families, splits and scorers, and the NEON look `M3/test`. No new arm joins the
  NEON look (lead, 2026-12-07).
- The registered TON analysis and the dev02 §0 power rule of H3, except as §4 states.
- The cap of 8.
- Any spent or reserved block. **No new test block is created.**

---

## 1. Pinned files (sha256 at writing)

| File | sha256 |
|---|---|
| `docs/plans/round3/ROUND3_BRIEF.md` | `945273c0af98eff07d40229eb721eecc8625b53d10d6f5241c2260281ad50b10` |
| `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md` | `d27480bd9ca6631da200f2227b362c9f95c590e92a8344e53e9328739e9bd928` |
| `docs/plans/round3/M3_round3_plan.md` | `ae7b9c423b801153242e47ff04162f248e47a0f43181ddc13d498ecae123c652` |
| `docs/preregistration/microbe_protocol.md` | `7580d2c8570085547add54f034b2d952ea55ab68cad8732c7d9f1ec5767e2ec4` |
| `docs/preregistration/microbe_ea_protocol.md` | `85ee36671775cc0ad0c90c77a75e80884e1ed4992e3d6f2ac49652f7f3f167e6` |
| `docs/preregistration/events_microbe_protocol.md` | `b9b2bf21d5cc59293dc44a3de03f4bfa24348000b47ed1769b3ace23accd5d85` |
| `docs/preregistration/microbe_split.json` | `aaeb05305afd8df9a1cc677f974d443b5417b1acdbd95ef1160368dd120626f8` |
| `docs/preregistration/microbe_split_lodo_x001.json` | `a61416982db82cd10323e2e565d00fda544fdb9c6bd339194f02486556e58caa` |
| `docs/preregistration/microbe_arch_v2_amendment.md` | `022841f3e94498efd94b4258449730472f790c5c2ef800556350cfe55d82eb6a` |
| `docs/preregistration/microbe_arch_v2_lead_rulings.md` | `e148a09def685f6fa730650e24ba384389daa1fe44d29c07151568da028ecd95` |
| `docs/preregistration/microbe_arch_v2_v4mr_lead_ruling_20261110.md` | `1a65d47ad65398827ad64d8e784d7a819c556ec17e65c8fa6d50d9a95625469e` |
| `docs/preregistration/microbe_arch_v2_deviations_01.md` | `a3fdc1ed74468123c96e744b88a25958762487e2f5106178b50d6f9a96245a58` |
| `docs/preregistration/microbe_arch_v2_dev01_lead_rulings.md` | `25b00774eba005c2bd73abb6fd838f886d3cbd531ec09925db95ff71acbcb86c` |
| `docs/preregistration/microbe_arch_v2_deviations_02.md` | `dc25373c1f51424fc7f108203799819a4b76e3531fc5ed8f22a4c9efa78c02f8` |
| `docs/preregistration/microbe_arch_v2_deviations_02_lead_rulings.md` | `b0358adcf16bc8d08961c1cd7ec1fbda0dca795190c27777359426212b7d604b` |
| `docs/preregistration/microbe_arch_v2_deviations_03.md` | `8bb00f7c6593301e13dd8f0d50a0f041c05e6896ee6a3401783cb38c60eaa4d1` |
| `docs/preregistration/microbe_arch_v2_deviations_03_lead_rulings.md` | `a1707b623b7ac1c3976db94d182f37c5a7bebf31b60cf3acee04831463d047ad` |
| `docs/preregistration/microbe_arch_v2_evidence/ea_partition.json` | `0947347cc28aa1a648abd9b74b67562f9ef4720fe08cdd6acec1e43483fc71d7` |
| `docs/preregistration/microbe_arch_v2_evidence/ea_water_chem_header.json` | `920f90fe7962e4cc9e58ea1ea48c1ea74c0a5160d4b706ba66d576843c2cdb03` |
| `docs/preregistration/microbe_arch_v2_evidence/zenodo_18668846.json` | `81acef9d1e67ddd5fcaf45d16666d32d2cd539a492708ca6ed5356784936d537` |
| `sentinel/models/microbe/testlook.py` (NEON guard) | `a8def2a45a314b1095d6fda44cce2df9f945ca90c1b40e6d1c172f840205c5c8` |
| `sentinel/models/microbe/testlook_ea.py` (EA guard) | `717ee477c906d2da80baf6ff02d8a6b1fb2374cbf66213d96e1dbd3b3a949233` |
| `tests/test_microbe_ea_testlook.py` | `8153f57dd5b7e6ffaaf1134c324b443c0390352b9edd2f9c6be8d80025dd68f1` |
| `sentinel/models/microbe/stamp.py` | `505343e35abf54d25a241af8d9fe15931c8d63493ce76b58fd1c95bcdd62bd61` |
| `sentinel/data/microbe_geo.py` | `4140ac21951879c0d5f6fc84bb98d0190a9266e06c911e88996a94456719bea3` |
| `scripts/data/download_ea_biofilm.py` | `4c4e31351aafbdc1a3e53491e5acf66eae0db90bbbb645fba181f1f20baf03fc` |
| `scripts/eval/microbe_final.py` (no GEO extension yet) | `fabc3fd40356faac6a6b6e8bd80cb583e47355795ce7fc7b0b1350f3f35f9b51` |
| `scripts/eval/microbe_geo_power.py` (authorised by `ea81ee3cefbb`) | `2eeabb69d5cc63df9d3db0d8b2ef3d05e42dd2d86c66a3ad6354c8e37c5719fc` |
| `scripts/train/microbe_arch_v2_cv.py` (shard-hashed) | `94ac5fa22d503ba43893341d951b5fb78c95c643c098977b3d3cc85ca8a98d66` |
| `sentinel/models/microbe/archv2.py` (shard-hashed) | `a92bbf5529795592ca36f54a2520a2d089f72e1c89c53fce87edf9ce649893ce` |
| `sentinel/models/microbe/niche.py` (shard-hashed) | `32d01a52205836827f3ba645c115ac284fca25596c1c66bed31084e650a0f07c` |
| `sentinel/models/microbe/seqset.py` | `296d9360dc18633801b60a92eb4a564fb73a6538bbcd00936f38e7aabc0aa747` |
| `sentinel/models/microbe/dna.py` (V4 window) | `291da5121adf71ed060bf1b19e2430bac2ce95e296e6b08a1e40a070f9aa0d98` |
| `scripts/train/microbe_round3_fold18.py` (NOW item a) | `8f1b8e7e289574886b9a9ba29c92064273f52a3387cbca61764203577c5ac5eb` |
| `scripts/eval/microbe_freeze_candidate_v2.py` (NOW item b) | `b4b99a684c8c95ff1199a069ea9ee315756b19adc9d2c0c4a18b5005f0b2f8bf` |

The NEON freeze candidate and the execution log change while this file is under review: the candidate is
regenerated as its pending items close, and the log is appended. Their hashes are pinned by the lead's freeze,
not here. The values at writing are in §7.

---

## 2. Lead rulings implemented (2026-12-07)

| Ruling | Where |
|---|---|
| R3-A **GO**, label-free gates first | §3 |
| R3-B: licence and key checks only | §5 |
| R3-C: **NO-GO** | §6 |
| H3 tightenings: the strongest simple baseline frozen at the NEON freeze joins the England comparators; WA-PLS; the classifier-genus Warren recipe | §4.1–§4.3 |
| OQ8 closed on the published hyperparameters | §4.4 |
| A3 committed effect, stated before its power table | §3.6 and §4.5 |
| A4 information rule and mechanical parity; A5 comparators; A6 citations | §3.1, §3.7 |
| A7 provenance (script files, `TrainingRun`, no commits); A8 compute | §3.8 |
| NOW: `xgb_clr_tuned` fold 18 under a re-derived bound; the NEON freeze candidate with the not-run list | §7 |

---

## 3. R3-A SeqShare-X: a bounded sequence residual for out-of-vocabulary units at cross-network transfer

### 3.1 Information claim (A4) and the ablations that switch it off

**What a tuned GBM cannot use.** England reads whose exact 150-bp harmonised V4 window does not occur in the NEON
development vocabulary.
- A table GBM drops them, or pools them into an "other" column.
- A genus GBM uses them only through a taxonomy assignment.
- SeqShare-X gives every window a learned response that is a smooth function of its sequence. It is trained under
  simulated vocabulary loss, so the response of an unseen window is borrowed from similar sequences.

**Ablations** (each switches one novelty off; all counted, none selectable):

| Ablation | What it switches off |
|---|---|
| (i) residual off (`s = 0`) | Everything. This is the frozen anchor itself (M\* or M\*_GEO), which is already in the H3 list. |
| (ii) VD-off | The residual is trained without clustered vocabulary dropout |
| (iii) seq-off | `g_θ(φ_k)` is replaced by a per-unit learned vector. Units unseen in training contribute 0. |

### 3.2 Model (all constants fixed here)

**Anchor `a(x)`.** The NEON-frozen model of the head's family, exactly as in the NEON freeze, applied to England with
OOV windows dropped, as stamped for H3:
- M\* for the primary heads and TON;
- M\*_GEO for the GEO heads.

The heads and their families are those of dev02 §4.2.

**Residual `r(x) = s · Σ_k π_k g_θ(φ_k)`**, summed over every retained window of the sample (the 150-bp view),
including OOV windows.
- **`π_k`:** relative abundance over all retained windows.
- **`φ_k`:** a frozen, label-free embedding.
  - The 5-mer count profile of the 150-bp window (1,024-d), L1-normalised, then PCA to 64-d.
  - The PCA is fitted once on the union of the NEON-development and EMP-freshwater windows (the 2,969 samples
    left after the cycle-6 exclusion; `microbe_emp_exclusion.json`).
  - **No England sequence enters the fit.**
- **`g_θ`:** Linear(64, 32) → ReLU → Linear(32, T), where T is the number of heads of the family.
  - AdamW, learning rate 1e-3, weight decay 1e-3, batch 64, at most 200 epochs.
  - Early stopping, patience 20, on an inner validation set of 15 % of the training *domains* (≥ 2; seed 0;
    `splits.inner_validation`).
- **Training targets:** the anchor's development-LODO out-of-fold residuals on its family's targets, standardised
  per target on the training fold; the loss is a masked MSE.
- **Clustered vocabulary dropout (VD).**
  - The NEON-development windows are clustered once, label-free, by greedy abundance-ordered clustering with ungapped
    Hamming distance ≤ 4 over the 150-bp window (about 97 % identity).
  - In each epoch, for each training sample, every window of a random 30 % of clusters is removed before pooling,
    and the sample is renormalised. The draw seed is the training seed.
- **Bound `s` ∈ {0, 0.25, 0.5, 1}:** chosen by 5-fold inner CV grouped by domain on the training rows. The
  criterion is the mean pooled Spearman over the family's targets, under the VD draw of the same seed.
  `s = 0` means the residual is off.
- **Seeds 0–2.** Ruling B4 applies: each seed must clear each comparator.

**Final England prediction.** `a(x) + r(x)`, from `g_θ` and `s` fitted on all NEON development rows of the family's
track. **No England row enters any fit, selection or calibration.**

### 3.3 Code location and the stamp guard

- The code lives in **`sentinel/models/microbe_r3/`** and `scripts/train/microbe_r3_*.py`. That is outside the NEON
  guard's frozen globs (`sentinel/models/microbe/*.py`), so writing R3-A code cannot change the NEON scoring hash
  after the NEON freeze.
- The England driver imports it, so the EA guard's import closure covers it.
- **Every R3-A entry point refuses** unless a registry row of experiment `microbe/prereg_snapshot` with
  `extra.written_by` = "lead" maps this file's path to its current sha256. This is the rule of
  `stamp.require_stamp`, applied to this file, with a unit test.

### 3.4 Gates (in this order)

**G-A1 and G-A2 are label-free.** They are computed once, after the England read stream (dev02 §5.2) and before
the ids freeze (dev02 §5.3), from windows only.
- **G-A1:** the median per-sample OOV read share (the share of a sample's retained reads whose 150-bp window is
  not in the NEON development vocabulary) is **≥ 0.25**.
- **G-A2:** at least **0.30** of the pooled OOV read mass lies in windows more than 3 mismatches (ungapped
  Hamming) from every NEON development window. Below that, nearest-neighbour reassignment already recovers it.

**Where the gate rows go.** Both numbers are logged once, from a script file:
- experiment `microbe_round3_gates`, split `m3r3/label_free`;
- metrics `oov_share_median` and `oov_far_share`.

That experiment and split are **not** recognised by the EA guard (dev03 §2.4). This is deliberate: they are
label-free rows, and a split starting `ea_england` would be read as a scoring row. **The EA guard constants are not
changed.**

**DG-A (development, NEON only, after the stamp).** Both conditions must hold:
- **(a)** On `lodo`, with a simulated vocabulary shift, R3-A's mean pooled Spearman over the 8 primary targets is
  ≥ that of V4-XGB-nn + 0.02.
  - In the simulation, a random 30 % of clusters is removed from the *training* folds only (draw seeds 0–2), so
    their windows are OOV in the held-out domain.
  - The anchor and every table comparator are refitted on the reduced vocabulary.
- **(b)** With no removal, the mean pooled R² of anchor + residual is ≥ the anchor's − 0.01.

**Any gate fails → R3-A is not run on England.** It is reported with the gate numbers.

### 3.5 Test block and estimand (existing reservation; rule A2 does not apply)

- **Block:** `M3E/test`. All 22 letter groups, about 1,620 linked runs. It is unspent and no label is on disk.
- **Estimand, as stamped for H3 (M3E §4; dev02 §4.4):**
  - Spearman ρ between prediction and label;
  - paired Δρ, R3-A minus each comparator;
  - a cluster bootstrap over the 22 letter groups, B = 2,000;
  - pooled R² and group-centred R² reported beside it.
- **New family "H3-A":** one hypothesis per determinand that is confirmatory under dev02 §0, at most 9 including
  TON.
- **Claim per determinand:** Δρ > 0 with the group-cluster CI excluding 0 against **every** comparator of §3.7
  (intersection–union), Holm over the family, in each of seeds 0–2.
- Its predictions are sealed in the same single look as H3 (dev02 §5.5).
- **Model list of H3-A:** the claim configuration plus ablations (ii) and (iii), reported descriptively. Ablation
  (i) is M\*. This list is separate from H3's list of at most 5 (ruling B8), and the lead rules on it.

### 3.6 Committed effect (A3), stated before the power table

**The smallest effect that matters is Δρ = 0.10** against every comparator. The justification:
- **(i)** The spreads already measured among leading NEON models are 0.014–0.052 R² per target (log E35). Gains
  of that size are inside model-choice noise and change no decision.
- **(ii)** Under the cross-release (primer) shift, a change of representation moved SC R² by +0.16 to +0.34 in one
  direction (registry `da6407251f37` vs `90a528aaaaf8` / `3e1d2b5b7768`). Effects of 0.1 and above are the scale
  that representation changes have produced under transfer.
- **(iii)** A gain of 0.10 in rank correlation is the smallest change that would reorder a monitoring network's
  site priorities in a visible way.

**Power at icc = 1.0 (rules A2/A3; counts only).** With icc = 1.0 the effective n is the 22 letter groups. Using the
dev02 §0 formula at ρ = 0.2 (SE(ρ) = 0.220), the paired MDE(Δρ) at 80 % power is:

| Holm k | r = 0.95 | r = 0.9 | r = 0.8 | r = 0.5 |
|---|---|---|---|---|
| 1 | 0.195 | 0.276 | 0.390 | 0.617 |
| 4 | 0.233 | 0.329 | 0.465 | 0.735 |
| 8 | 0.249 | 0.352 | 0.498 | 0.788 |

**Consequence, fixed now: H3-A is DESCRIPTIVE ONLY under A3.** Every MDE is above 0.10, so no scoped label is
possible for R3-A on this block. R3-A is run, if its gates pass, as a **measurement**: does sequence-awareness help
cross-network transfer? It is reported with its intervals and the words "not separable at this power" wherever they
apply. **P(label | this file) = 0.**

### 3.7 Comparators (A5, A4 parity)

All comparators are trained on NEON only, on the same rows, with the same targets and the same seed rule. Unit caps
differ by design, because the information claim *is* the use of all windows. Row counts per fold are logged for
every model.

- **Published method, from code opened today:** the Warren et al. 2026 recipe, as fixed in §4.3–§4.4, in both of
  its genus versions:
  - the stamped exact-window mapping;
  - the classifier genus.
- **Published inverse family:** WA-PLS[V4] (ter Braak & Juggins 1993; run in M3).
- **Strongest simple baseline:** the per-head model frozen at the NEON freeze (§4.1).
- **Simple, same information handed to tables:**
  - **V4-XGB-nn** and **V4-Ridge-nn:** each OOV window is reassigned, label-free, to its nearest NEON development
    window by ungapped Hamming distance (ties to the more abundant), then the frozen tables are applied;
  - **SeqBin-XGB:** XGB on abundance histograms over 256 k-means bins of `φ` (fitted on NEON-dev + EMP windows),
    with OOV windows assigned to the nearest bin. This is the fixed-featurisation version of `g_θ`.
- **Tier-0:** GlobalMean and Ridge[DOY], as M3E §3.
- **Matched ensemble control (X8):** Ens[V4-Ridge-nn + V4-XGB-nn], beside the baseline-only Ens[Ridge + XGB] on
  genus.

### 3.8 Cap, compute, kill rules

**Cap.** 3 counted configurations (the claim configuration plus ablations ii and iii); ablation (i) is M\*. No spare.

**Compute** (A7, A8):
- **GPU:** ≤ 2 GPU-h in total, on any idle GPU through `sentinel/core/gpu.py` with `--min-free-mb`. Each job ≤ 2 h.
  The residual MLP takes minutes per fold-seed.
- **CPU:** ≈ 30 h, at ≤ 6 threads per job and ≤ 4 concurrent jobs. The items:
  - embeddings and clustering, 1–2 h;
  - nearest-neighbour reassignment, about 1 h;
  - SeqBin-XGB and the -nn tables, 6–8 h;
  - the DG-A simulation, about 10 h;
  - the classifier genus and the Warren recipe (§4.3–§4.4), sized before they run.
- **Records:** every run inside `TrainingRun`; registry rows only from script files; no commits.

**Disk.** ≤ 0.5 GB new. The SILVA reference of §4.3 is about 0.3 GB [UNVERIFIED size; `df` before the download].

**Kill rules.** Any one of these stops R3-A:
- G-A1, G-A2 or DG-A fails;
- the inner CV selects `s = 0`;
- the dev02 §0 rule leaves fewer than 2 confirmatory determinands;
- the budget is exceeded: 2 GPU-h or 35 CPU-h;
- any England label is touched before the EA freeze.

---

## 4. H3 tightenings (architecture-v2 deviations file 04 content)

These change the comparator list of dev02 §4.3, before the ids freeze and before any England label exists. They are
**tightenings**: every one adds a comparator. They apply to H3 and to H3-A.

### 4.1 The strongest simple baseline frozen at the NEON freeze joins the England comparators

- For each England head, the strongest simple baseline of its NEON family is added: the best development-LODO model
  of the amendment-§6 parity list that is not the candidate, pinned in `FREEZE_microbe.json`.
- In the candidate of 2026-12-07 (`model.strongest_simple_baseline` and `model_geo.strongest_simple_baseline`), the
  values are as below. The NEON freeze fixes them.

| Head | Family | Strongest simple baseline (development R²) |
|---|---|---|
| log_tp | P | `ridge_v4clr` (0.311) |
| log_doc | P | `tabpfn_v4clr` (0.404) |
| log_sc | P | `xgb_v4clr_3000` (0.814) |
| do | P | `xgb_clr_context` (0.471) |
| log_no3 / TON | P | `tabpfn_clr` (0.264) |
| ph | G | `wa_pls` (0.679) |
| log_cl | G | `tabpfn_clr` (0.209) |
| do_sat | G | `rf_clr_tuned` (0.227) |
| log_nh4 | G | `xgb_clr_context` (0.375) |

- **Context baselines on England.** England has no coordinates (M3E §3). A +context baseline is applied there with
  DOY context only, exactly as the M\* England form.

### 4.2 WA-PLS[V4] joins

WA-PLS[V4] joins the England comparators for every head (the published inverse family; the best NEON development
model on pH and DIC). England windows absent from NEON contribute nothing to it, as for every table.

### 4.3 Classifier-genus Warren recipe

The stamped England genus mapping (exact window match to NEON RDP genera; unmatched = unassigned) leaves OOV windows
unassigned. A second version assigns genus to **both** NEON and England windows with **one** classifier:
- **Classifier:** the RDP naive Bayesian classifier (Wang et al. 2007): k = 8, bootstrap confidence, genus at
  ≥ 90 % (Warren et al.'s threshold).
- **Reference:** SILVA 138.2 SSU Ref NR99, trimmed in silico to the harmonised window.
- **Declared deviation from Warren:** 100 bootstraps, where Warren used 1,000, for CPU. Windows carrying the last
  0.5 % of read mass in each dataset are left unassigned and reported.
- **Download:** the SILVA file needs a licence row in `docs/licenses.md` and `df` before it [licence UNVERIFIED;
  lead approval of the download].
- Genus relative abundance from this classifier feeds the Warren RF and XGB (§4.4).
- **Both genus versions are comparators. The stronger, per head, is the "published method" behind any claim.**

### 4.4 OQ8 closed on the published hyperparameters

The authors' accepted manuscript (NORA eprint 541561; opened 2026-12-07; text extracted from the PDF) prints the
optimal hyperparameters per model and target. They are used as published.
- Train and test genera are filtered as the authors did: genera below 0.001 % aggregate relative abundance, or
  found in fewer than 10 samples, are removed. The filter is applied to the NEON training rows only.

| Model | Target | Published values |
|---|---|---|
| RF | nitrate-N | `max_depth` None, `max_features` 0.5, `min_samples_leaf` 1, `min_samples_split` 5, `n_estimators` 300 |
| RF | TON | `max_depth` None, `max_features` 0.5, `min_samples_leaf` 1, `min_samples_split` 9, `n_estimators` 400 |
| XGB | nitrate-N | `colsample_bytree` 0.7, `gamma` 0.148153724, `learning_rate` 0.1, `max_depth` 3, `min_child_weight` 6, `n_estimators` 300, `reg_alpha` 0.1, `reg_lambda` 0.809361155, `subsample` 0.8 |
| XGB | TON | `colsample_bytree` 0.6, `gamma` 0.068356481, `learning_rate` 0.1, `max_depth` 3, `min_child_weight` 5, `n_estimators` 300, `reg_alpha` 0, `reg_lambda` 0.821926636, `subsample` 0.6 |

- **TON** (the registered head) uses the TON values; nitrate-N is the sensitivity.
- **Every other determinand.** The authors published no optimum for these. The published *procedure* is run:
  `RandomizedSearchCV`, `n_iter` 500, `cv` 10, `random_state` 42, default R² scoring, over the authors' spaces as
  read from their scripts on 2026-12-07 [opened via WebFetch of the raw files]:
  - **RF:** `n_estimators` {100, 200, 300, 400, 500}; `max_depth` {10, 20, 30, 40, None}; `min_samples_split`
    randint(2, 20); `min_samples_leaf` randint(1, 20); `max_features` {'sqrt', 'log2', 0.5, None}.
  - **XGB:** `n_estimators` {20, 50, 100, 200, 300, 400}; `max_depth` randint(3, 10); `learning_rate`
    {0.1, 0.2, 0.3, 0.4}; `subsample` {0.6, …, 1}; `colsample_bytree` {0.6, …, 1.0}; `gamma` uniform(0, 0.2);
    `min_child_weight` randint(1, 10); `reg_alpha` {0, 0.1, 0.5}; `reg_lambda` uniform(0, 1).
  - The search runs on the NEON development rows only, with the authors' random 10-fold inner CV. That is their
    procedure; it is leaky across sites, and that is disclosed.
- **Cost rule.**
  - The full search runs only for determinands that are **confirmatory** under the rule that governs H3 (§4.5).
  - A descriptive determinand uses the TON values, labelled "published configuration, not re-tuned".
  - The size of the search (5,000 fits per model and determinand) is timed on one determinand before the rest,
    with its own declared bound.

### 4.5 Rule A3 applied to H3 itself: a ruling is needed

**Committed effect for H3:** Δρ = 0.10, on the same justification as §3.6.

At icc = 1.0 (22 groups), H3's MDE(Δρ) is 0.39–0.50 at r = 0.8 for Holm k = 1–8, so **every H3 determinand would be
descriptive under A3**. The stamped dev02 §0 rule instead bounds the ICC label-free from the frozen models'
predictions, and keeps a determinand confirmatory if its MDE(Δρ) at that bound is ≤ 0.20.

**The lead rules which rule governs H3, before the ids freeze.**
- **M3's reading:** A3 says "each labelled track", while A2 limits the icc = 1.0 planning rule to new blocks. If A3
  governs, **H3 is descriptive in full, and M3 has no route to any label in round 3.**
- M3 does not choose between the two.

---

## 5. R3-B: licence and key checks only

Label-free, and no chemistry file is opened or downloaded. Each check is recorded in a dated note,
`docs/plans/round3/M3_r3b_checks.md`, with the URL opened, the date and the answer.

| Source | Checks |
|---|---|
| **NOMIS** (Zenodo 13897903, CC BY 4.0 [opened]) | The record's file list and description only. **`Processed_Data.zip` is not downloaded**: it holds metadata that includes chemistry. ENA/SRA PRJNA781406 run metadata: the presence of date and coordinate fields. |
| **LakePulse** | ENA PRJEB38100 run metadata (dates present [opened]). The data-access terms page for full-precision chemistry: licence and a site key. |
| **Lakes380** | The data-availability statement: whether chemistry is same-visit, the licence, and a site key. |
| **EMP freshwater** (on disk) | Already counted: pH 71 locations and NO3 47 after the exclusion. No further action. |

**Outcome rule.** A source "qualifies" only under criteria q1–q6 of plan §6.2. **Any R3-B training arm needs a later
amendment**; this file releases none.

---

## 6. R3-C: NO-GO

The region-invariant contrastive unit encoder is not built in round 3:
- every M3 block contains the harmonised V4 window;
- close prior art exists (Micro16S, 2026 [UNVERIFIED]).

The design note in plan §6.3 is kept for the record only.

---

## 7. NOW items (not new arms) and their records

**(a) `xgb_clr_tuned`, family G, fold 18 (domain D19).**
- The 2026-11-14 stop is recorded, and the re-derived bound is in log **E45**: 78 min, 1.5 × the slowest of the 18
  finished folds (51.5 min); lead rule E39; A8 cap 2 h.
- Launched 2026-12-07T21:04:28Z, detached, through `scripts/train/microbe_round3_fold18.py` (one `TrainingRun`).
  The chain is fold 18 → the one merge-and-score step → the GEO power file (authorised by `ea81ee3cefbb`), each
  only after rc 0 of the previous step.
- Status file: `sentinel_runs/microbe/round3/fold18_chain.status`.

**(b) NEON freeze candidate** `docs/preregistration/FREEZE_microbe_candidate.json`, written 2026-12-07 by
`scripts/eval/microbe_freeze_candidate_v2.py`. Version at writing: sha256
`c5a24ba3af8e4b0d175547a053c7829db684371eafdfddc14b6505e7d2c324d7`.
- **Selection:** M\* = `ens_ridge_v4clr+xgb_v4clr` on `lodo` (0.3250).
  - It ties within 0.005 with itself on `lodo_x001` (0.3245). The tie goes to the primary track. **This application
    of the tie rule is flagged for the lead.**
- **M\*_GEO** = `xgb_v4mr`, G3 (0.3758). Wording: "table model with taxonomy labels" (ruling B12).
- **Not-run list:** D2; D3b; G5; G2/G4/G6; G10 and the D4 +QMP twins; `niche_s_qmp`; H4; GAS-3; cycle-6 #5 and
  MiCoDa; the DNA-LM reserve slot.
- **Pending items** (the candidate is regenerated, never edited, when they close):
  - the `xgb_clr_tuned` G merge;
  - the GEO power file;
  - the event-track development run;
  - the GEO extension of `microbe_final.py` and its tests;
  - the independent review (ruling I-05);
  - the commit and push (L1);
  - the systematic novelty search;
  - chmod 0444.
- **No new arm joins the NEON look.**

---

## 8. What may happen before this file is stamped, and what may not

**Allowed now:**
- R3-A code and synthetic-data tests, in `tests/` only;
- the label-free England read stream, after its guard review (dev02 §5.1–§5.2);
- the G-A1/G-A2 computation, which is label-free;
- the NOW items of §7;
- the R3-B checks of §5.

**Not allowed before the stamp:**
- any development number for R3-A, its ablations, V4-XGB-nn, V4-Ridge-nn, SeqBin-XGB or the classifier-genus
  recipe;
- the SILVA download;
- any England label.

**Never:**
- an England row in any fit;
- an edit to a stamped file;
- a git commit by M3.

---

## 9. What the lead can check

- The §1 hashes reproduce with `sha256sum`.
- §3.6's table reproduces from n_eff = 22 and the dev02 §0 formula.
- No R3-A code, gate row or `microbe_round3_gates` row exists at writing (registry, parsed fields).
- `sentinel/models/microbe/` is unchanged by this round (its hashes are in §1).
- `docs/preregistration/microbe_arch_v2_log.md` E45 holds the fold-18 bound derivation, written before the fold's
  first output.
