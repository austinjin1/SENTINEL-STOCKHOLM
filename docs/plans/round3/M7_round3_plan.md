# M7 SENTINEL-Lite (`lite`) — project Round 3 (Dec 2026): plan review and proposals

**Written by:** M7, 2026-12-07, 15:57 EST (`date` read immediately before writing). **Phase 1** of
`docs/plans/round3/ROUND3_BRIEF.md`.

**What this file is not.** It is not a pre-registration. It fits nothing, computes no validation metric on any new arm,
reads no label value in any reserved or unseen block, and writes no registry row. It edits no other file.

**Names.** "Round 3 (Dec 2026)" means the project round opened by the brief. The internal Lite "round 3" of
2026-11-13/14 is called **the entry-21/22 round** here. It closed with no label (`lite_round3_prereg_20261113.md`,
`lite_round3_record_20261114.md`, lead stamps of entries 21 and 22). Proposed names that cannot collide with it:
- the amendment is **entry 23**, at the path the brief prescribes (`docs/preregistration/lite_round3_amendment.md`);
  its first line says "project Round 3 (Dec 2026)";
- registry experiments use the prefix `lite_r3dec/…`;
- arms are `r3dec_*`;
- the new block is **TF25** and the river extension is **P2X**.

**Tags used below.** [V] = I opened the source this session. [H] = only the literature helper opened it, so it is
unverified by me. [S] = search snippet only, unverified. Registry ids are 12-hex row ids, each re-read this session
from `results/registry.jsonl`. "Counts-only inventory" means numbers produced by read-only scripts on 2026-12-07.
Those scripts read identifiers, coordinates, dates, roles and result-count or presence flags, never a label value.
The scripts live in the session scratchpad (`…/scratchpad/m7r3/`), which is temporary. Phase 2 regenerates every
such count from a script under `scripts/` and registers it through `log_result` before any stamped document uses it.

---

## 0. Summary

- **Status.** Negative on the 4-state Test-A, which is spent. Neither round since then earned a label: round v2
  (entry 20) and the entry-21/22 round. On validation, Lite now **ties** the strongest baselines rather than losing to
  them:
  - Secchi: 34.3–35.7 MdSA against TabPFN's 34.6;
  - turbidity: best of any model on the point estimate, by 3–8 points;
  - TSS: tied with the DenseNet comparator.
- **Diagnosis.** The cause is information plus test power, not capacity. Once the network gets location and season,
  every good learner lands within about 2 MdSA of every other on Secchi, and no block can resolve differences that
  small:
  - minimum detectable effect (MDE) on Secchi: about 6.6 points on val and 8.2 on Test-N;
  - MDE on turbidity: about 46 on Test-N.
- **New fact.** Planetary Computer now serves **NAIP 2024 (13 states) and 2025 (30 states)** [V]. That allows a
  genuinely unseen, future-cycle block, **TF25**. By the counts-only inventory it has about 3× Test-N's effective
  Secchi clusters (Secchi MDE ≈ 5). It is still not powered for the 3–8 point turbidity margins seen on val.
- **Proposals**, ranked by expected P(scoped label) per GPU-hour:
  1. **ANCHOR-CF on TF25**: the bounded, context-free residual on a cross-fitted GBM anchor; about 2.3 GPU-h.
  2. **WaterMAE-CF**: colour-preserving masked pretraining on unlabelled NAIP water chips, including 2024–25 imagery
     from water bodies that are not in the test block; about 4.4 GPU-h.
  3. **RiverLite on P2X**: a river turbidity-family track, conditional on a counts-only gate; about 3.7 GPU-h.
  4. **DISTIL-Lite**: distillation at scale, the only remaining route to H-G6's distillation condition (H2); about
     4.5 GPU-h.
- **Honest outlook.** Before the lead's cross-cutting rulings of 2026-12-07, P(at least one scoped M7 label in
  Round 3) was about 5% (2–9%). **Under ruling A3 it falls to about 1% (0.5–3%)**: with committed effects of about 10%
  relative, only TF25 Secchi can be a labelled track, and even that only if the lock count reaches about 325 lake
  units (§8). Candidates 1, 2 and 4 compete for one TF25 carrier.
- **Recommendation (revised in §8):** at most about 2.5 GPU-h for M7 this round: the TF25 build plus candidate 1, as
  a powered benchmark with a Secchi-only labelled endpoint. Candidate 2 only as a science test of unlabelled-data
  information, if the lead wants it. Candidates 3 and 4: counts or gates only.

---

## 1. Where the model stands

### 1.1 Test looks and labels so far

| Block | When | Result | Registry ids |
|---|---|---|---|
| 4-state **Test-A** (`test`, 1,178 chips) and **Test-B** (`test_time`, 747 chips) | single look 2026-11-09, 22:05–22:30 UTC, `FREEZE_lite.json` (`a066b57a…`) | **H-G6 FALSE; label "negative".** Secchi ensemble vs GBM-RGBN **+10.21 [4.45, 14.21]** (student worse); vs band-ratio +0.22 [−5.97, 4.45]; H2 (KD) +1.55 [−1.74, 3.50]: did not replicate | claim `020349964465`, seal `432e108334ca`, H1 `27c2036143e5`, `69544796d20b`, H2 `956bba98c8b9`, verdict `3f11f8e287cc` |
| National **Test-N** / **test_time_n** | never looked at | no rows under any `lite_national_test*` experiment (checked); no national freeze file exists | — |
| **test_p2** (rivers, FNU) | never looked at | descriptive by Q12 (floor ≥ 100 chips in ≥ 40 water bodies not met); one hardened descriptive look is authorised in principle and has not been run | lock `03323db99ad9`, index `3ea898947cbd`, stratum `68dfce1e2a72` |
| Round v2 (entry 20) | validation only | no configuration earns the frozen §8a label; slot 8 (A1, S = 0.8002) fails the H1 Secchi fence against 8 of 26 baselines | stamp `5879088974eb`, record `eac1d713648f` |
| Entry-21/22 round | validation only | `context_free` fails the Secchi fence on both selection units; `gate_context_free` dropped; no label | prereg `250e45e7dbb0`, code state `1d18b529baad` |

Ledger: 25.0 of the 45 GPU-h round-v2 ceiling has been used, with nothing open (entry 22 §22.7). Round 3 needs a
new allocation from the lead.

### 1.2 Best validation numbers on live tracks, against the bar

National validation (val ∪ val_n) uses 3-seed ensemble MdSA with water-body cluster CIs. Rows:
- Secchi: n = 1,310 lake chips, 470 groups;
- turbidity: n = 597;
- TSS: n = 451;
- `val_p2` (FNU): n = 153, of which 91 sit in one water body (effective water bodies 2.72); **descriptive**.

The bar is a paired CI that excludes 0, after Holm, against **both** the strongest published method and the
strongest simple baseline, on an unseen block. No paired v2 comparison has been run (entry 20.6), so the
validation side can only show point estimates.

| Target | Best counted Lite arm | Best uncounted ablation | Strongest simple (val) | Strongest published-style (val) | Binding frozen-list baseline |
|---|---|---|---|---|---|
| Secchi | `context_free` **35.228** [30.6, 39.6] `98d9b92e7cb4` (per-seed mean 34.751, entry 22 §22.2); slot 7 35.702 `4e9e16572c0e` | A3 **34.307** `54d26101d704` | **S10 TabPFN 34.646** `0675c6c5e811` | P3b DenseNet-parity (lr 1e-4) 36.092 `3e3ae4cdd305` | `gbm_rgbn_ctx` 36.511 `dfbd4e66ca9c` |
| Turbidity | `context_free` **79.773** [67.9, 95.5] `5886c189d3ef` | A3 80.389 `9ddcc4e02ff8` | S8 GBM-parity-MT 84.333 `93e3c739c1d4` (S11 GBM-stacked 83.125 `cc3209992dd3` uses our CNN embedding) | P3a DenseNet (lr 3e-4) 87.451 `1ceb961a4c60` (instability counts must be reported beside it); P3b (lr 1e-4) 87.880 `e4f764123be4` | `gbm_rgbn_ctx` 110.222 `efe7bfaf4fa0` |
| TSS | slot 8 A1 **77.802** [64.9, 91.8] `52f321a9a51c` | A1 no-KD 77.952 `b1ff658253c0` | S10 89.528 `5db544bd7f98` | **P3b 78.064** `afbf6a22414f` | `gbm_rgbn_ctx` 95.270 `2fcfc379e856` |
| `val_p2` FNU (descriptive) | A3 137.309 `43f9f9b4ddbe` (A3 is a counted config of the P2 cap) | — | S11 141.425 `29aced85e64b`; S8 144.917 `35d7e298649f` | P3a lr 3e-4 183.479 `e9159fb6e7b3` | anchor S6 163.844 `4f15932a7148` |

Against the bar:
- **Secchi**: no counted arm is ahead of TabPFN on either selection unit.
- **Turbidity**: `context_free` is ahead of every comparator on the point estimate, by 3.4 (S11), 4.6 (S8) and 7.7
  (P3a). Its own marginal CI half-width is about ±14.
- **TSS**: A1 is ahead of P3b by 0.26.

None of these leads is near a detectable size (§1.4).

### 1.3 Spent blocks

- **4-state Test-A (`test`) and Test-B (`test_time`)**, both looked at on 2026-11-09.
- **Never reused** for training, tuning or a claim.
- The water bodies of those blocks hold new-cycle rows, discussed under TF25 (§6.0). Those rows are **not** the spent
  rows, but their use is a lead ruling (§7, N2b).

### 1.4 Unseen blocks still available: counts and power

**How MDE is computed (counts only).** Paired CI half-widths are taken from registered national-2 validation
comparisons of a CNN student against GBM-RGBN:
- **Secchi**: h = 3.98 (`c1a2d428364e`, [0.34, 8.29], n = 1,310, 470 water bodies), at effective water bodies
  ≈ 92 (`addendum_counts.json`);
- **turbidity**: h = 28.0 (`ec634f9c94d3`, [−43.68, 12.36], n = 615, 162 water bodies), effective ≈ 29.9;
- **TSS**: h = 14.9 (`8def7333702d`, [−15.89, 13.89], n = 464, 139 water bodies), effective ≈ 29.4.

Each h is scaled by √(effective_ref ÷ effective_block). Then MDE₈₀ = 1.65·h, which is one-sided Holm over 6 tests
(z = 2.39) plus 0.84 for 80% power, divided by 1.96.

**Caveat.** Pairs of more similar models (for example, a hybrid against TabPFN) have smaller paired SDs, so these
MDEs may be up to about 1.5× pessimistic. Effective water bodies = (Σn)²/Σn² over water bodies.

| Block | Status | Secchi (lake) chips / water bodies / effective | Turbidity | TSS | MDE₈₀ (Secchi / turbidity / TSS) | Note |
|---|---|---|---|---|---|---|
| **Test-N** (773 chips, 42 states) | reserved, unseen | 301 / 130 / **58.4** | 460 / 122 / **30.3** | 262 / 99 / **29.7** | **8.2 / 46 / 24.5** | Counts-only inventory of `labels_national2b.parquet` and `lite_split_national2b.json`. Label rule: frozen §8a ("State of the art does not apply"; First-in-class needs Secchi **and** turbidity-or-TSS against every baseline). A new target-scoped label here is ruled out (lead, 2026-11-10). |
| **test_time_n** (426) | reserved, descriptive by protocol | 120 / 78 / 43.6 | 248 / 96 / 18.3 | 144 / 73 / 21.8 | — | Later dates of training water bodies. |
| **test_p2** (187 chips) | reserved, descriptive (Q12) | — | FNU 187 / 38 / **10.1** | — | ≈ 80 (FNU) | `68dfce1e2a72`; all rivers; the largest water body holds 46 chips. |
| (val ∪ val_n, reference) | development | 1,310 / 470 / ≈ 92 | 597 / 155 / 29.9 | 451 / 136 / 29.4 | 6.6 / 46 / 24.6 | — |
| *Unreserved unseen pool:* "fresh" lakes whose every chip is `excluded`, in **test-role 25-km blocks** | unseen; never trained on or scored | national-1 test blocks 163 / 73 / 43.5; national-2 test blocks 427 / 192 / 91.2; 4-state test blocks (spent geography) 444 / 183 / 116.5 | 0 | 0 | — | Counts-only inventory (§A.2). Secchi only (±7 d additions). Removed by N4 rules 2–3. |
| *Unreserved pool:* extra ±7 d dates in Test-N-only water bodies | unseen | 480 / 102 | 0 | 0 | — | Adds chips, not water bodies; little power gain. |
| ***TF25*** (new, §6.0) | proposed; unseen by construction | **≈ 560–600 lake chips; effective ≈ 120–200** | **≈ 245–310 chips; effective ≈ 65–80** | **≈ 165–250; effective ≈ 35–50** | **≈ 4.5–5.8 / 28–31 / 19–22** | Estimate: counts-only inventory with deflators (§A.3). Recounted exactly at lock. |

**Reading.** On Secchi no available block can confirm the ≤ 2-point differences we observe. On turbidity and TSS every
block is more than 3× short of confirming the 3–8 point leads over the strongest comparators. **Power, not
architecture, is the binding constraint for any label.**

---

## 2. What round v2 (and the entry-21/22 round) tried, and what it showed

All results are 3-seed ensemble MdSA on the same validation rows (Secchi / turbidity / TSS), with the `val_p2` FNU
figure where it matters.

| Arm | Outcome | Registry ids (Secchi / turbidity / TSS) | Information vs capacity |
|---|---|---|---|
| Re-runs of configs 1–6 on national-2b (location-free students and the context-FiLM pair) | Best location-free: config 3 (crop256, KD 0.3) 48.35 / 93.22 / 94.08. Context-FiLM config 6: 40.44 / 96.48 / 89.11 | `61757e154160` / `a1f7401a7eb8` / `d25a70813546`; `5ea926bf3a91` | Adding lat/lon/DOY alone moved Secchi 48 → 40. The v1 deficit was **missing information**. |
| Slot 7 **ANCHOR-Lite** (cross-fitted GBM-parity anchor + bounded residual + context FiLM) | 35.70 / 97.76 / 97.39; `val_p2` 283.49 (anchor alone 163.84) | `4e9e16572c0e` | Network vs its own anchor: −0.82 Secchi. On P2 it is **+119.65**: context carried national statistics out of domain. |
| Slot 8 **A1** (no anchor, context-complete), **selected** (S = 0.8002) | 37.62 / 93.82 / **77.80**; fails the Secchi fence against 8 of 26 | `7f34436f2129` / `8cb132b05407` / `52f321a9a51c` | Best TSS of the round. Without an anchor, Secchi is worse. The anchor's value depends on the **target**, not the architecture (lead, part 14.3). |
| No-KD twins of slots 7 and 8 | every target inside the parent's half-width; three of four better without KD | `ea05e445c190`, `474d7e88b1b8` | **KD carries no information** (entry 17, branch 1) |
| ANCHOR-Set (set encoder over water pixels, 307,341 parameters) | 35.52 / 95.98 / 102.67 | `9cac138d4f4e` | Same as the CNN. Spatial convolution adds nothing over a pixel set for Secchi. |
| A3 (context removed from FiLM and heads) | **34.31 / 80.39** / 92.18; `val_p2` **137.31** | `54d26101d704` / `9ddcc4e02ff8` / `80773ad064ae` / `43f9f9b4ddbe` | The only movement outside the half-widths. The context-free residual carries the image's turbidity information (−17 against its anchor) and transfers better. |
| A4 (original targets, reduced rows) | 36.02 / 109.92 / 87.41 | `abd71b1f852c` | The recovered labels are worth about nothing nationally (entry 20.7) |
| A5 (centre-window pooling only) | 34.76 / 97.10 / 94.22 | `f0b5c4553962` | Whole-chip attention adds nothing |
| `context_free` (entry 21; KD 0) | 35.23 / **79.77** / 94.63; per-seed 34.75 | `98d9b92e7cb4` / `5886c189d3ef` / `a588aeb71ddb` | Indistinguishable from A3 (entry 22.4). The ensembling step swings Secchi by up to 1.52 points against a median ranking gap of 0.30. |
| `gate_context_free`, `anchor_gate`, `context_heads_only` | not run (premises lost; entries 21 and 22) | — | — |
| Comparators S1–S11, P1, P2a/b CyFi-style, P3a/b HydroVision-style DenseNet121 (about 8 M parameters, 80 epochs) | S10 TabPFN best on Secchi; S8/S11 GBMs close to the CNN on turbidity; DenseNet-parity ties A1 on TSS; P3a lr 3e-4 unstable (predictions up to 10^1494 on unlabelled chips) | §1.2 | An **8 M-parameter CNN with the same inputs does not beat the 1.4 M hybrids**. Capacity is not binding. |

What the round established:
1. **Information:** location and season carry about 10 MdSA of Secchi signal beyond colour. Scene statistics add
   +0.01 for the GBM (S5 36.511 vs S6 36.517).
2. **Capacity:** larger nets do not help.
3. **KD:** null on two independent twins.
4. **Context inside the residual:** harmful out of domain.
5. **Measurement:** the selection unit is noisier than the gaps it ranks.

---

## 3. Open defects touching M7 (`REVIEW_REPORT_CODEBASE_2026-11-24.md`), with fixes. These go first in phase 2

| # | Defect (review item) | Evidence (checked 2026-12-07) | Fix plan (phase 2, before any new arm) | Needs |
|---|---|---|---|---|
| D1 | **Unreported results** (W1): RESULTS.md has the 2026-11-09 Test-A entry only; round v2 (entry 20) and the entry-21/22 round are absent | `grep` of RESULTS.md | Draft both entries from registry rows only (ids in §1–§2, including every negative and the "honest frame" sentence of entry 20.5), for the lead to insert | lead edits RESULTS.md |
| D2 | **Red-edge comparison confounded** (W2g): "S2 teacher 36.2 vs NAIP student 48.9" mixes sensor bands with model class. On the same 321 chips the reviewer found NAIP GBM-RGBN 42.7 and GBM+context 39.4, so the band-attributable gap is about 6.5 (against GBM-RGBN) or 3.2 (against GBM+context) | teacher row `b41eab495b6c` (36.201, n = 321) | (a) Register same-chip descriptive rows (GBM-RGBN, GBM+context, student ensemble) computed from the **sealed** Test-A prediction files by a saved script, `scripts/eval/lite_redge_samechip.py`, citing `SHA256SUMS`. This re-scores no model, makes no claim, and is labelled post-hoc descriptive. (b) Rewrite the RESULTS.md sentence as a same-class comparison. (c) Define any future red-edge gap **within one sensor and one model class** (S2 GBM with vs without B5) on **validation** rows outside every M2 test-role lake. Descriptive only. | lead OK to read the sealed artefacts |
| D3 | **Numbers without registry rows** (W3): glint 53.1 → 86.1 and the same-chip student 48.9 come from `test_look/test_results.json` (mode 664, not hashed in `SCORED.json`) | file mode checked | Register both, append-only, from the artefact by the D2 script. The lead hashes `test_results.json` into a new dated record and sets it to 0444. | lead |
| D4 | **Rows whose code is not preserved** (W3/W4): **16 M7 rows** were written from stdin | 8 in `lite_val_compare_national_all` (`9dee95f8f117`, `895d03508922`, `295eb8d5db7b`, `7c50e55ea601`, `4924fd90d8a4`, `d8c5724b64ae`, `29c5ec4c2088`, `0a5b7691c687`); the label pin `6bebe3649244`; DenseNet weights `e7ebd23c8ede`; prereg/code-state `d2e93e086ce7`, `3ff4e4948452`, `eac1d713648f`, `6ea82d8c31c9`, `c433bc10739b`, `0d077940fc5d` | Re-derive the 8 comparison rows with a saved script under `scripts/adhoc/`. Register superseding rows that cite the old ids; values must agree to 1e-9, or the disagreement is reported. For the label pin and weights rows, register a provenance row pointing to the saved generator and its sha256. The lead decides the lead-written rows. | lead for lead rows |
| D5 | **Data-layer bug** (W6): the shared WQP loader reads `_qc_rejects`/`_unmapped`, so `naip_matchups/national*` are contaminated, with no manifest warning. Lite labels are corrected in model code (`wqp_rule` → national-2b, `6bebe3649244`). | review W6 | Every Round-3 build (TF25, P2X) reads labels only through `sentinel/models/litev2/wqp_rule.py` (M2's `wqp_surface`), enforced by a new test asserting no call to `load_wqp('processed')`. The lead fixes the shared loader and stamps the affected manifests. Disclose the 0.19–0.53 % cross-organisation duplicates and drop them in new builds by (site within 100 m, date, value) **inside the locked builder**. | shared code: lead |
| D6 | **Pinned or stamped files still writable** (W8) | 664: `lite_round3_record_20261114.md` (entry 22; sha **verified unchanged** at `67a5689b…`), `lite_split.json`, `lite_split_national.json`, `lite_split_national2.json`, `FREEZE_lite_candidate.json`, `test_look/test_results.json` | Lead sets them to 0444. M7 checks the hashes first and reports. | lead |
| D7 | **Stray artefacts** (O1): four 5.5 MB `*.data` files and `sym_shape_infer_temp.onnx` in the repo root, dated 2026-11-10 19:57; these are onnxruntime temp files from **M7's** INT8 export test | `ls` of the repo root | Delete with lead OK. Make `litev2/export.py` run shape inference in a temporary directory, with a test (an L-5 code-state change). | lead OK |
| D8 | **Registry key mix** (O2): M7 rows use both `M7-lite` and `lite` | registry scan | All new rows use `lite` (`docs/NAMES.md`). Old rows are never rewritten. | — |
| D9 | **Coverage gap:** the 11-24 review did not read `sentinel/models/litev2/`, `litessl` or the national tracks | review "Coverage gaps" | Before the first Round-3 fit, an independent read-only review of the reused paths: `anchor_store`, `harness`, `nets`, `fit`, `export`, `rows`, `p2`/`p2_index`, `wqp_rule`, and the TF25 builder | lead commissions |
| D10 | **Failing guard:** `tests/test_lite.py::test_scoring_hash_covers_scorer_import_closure` | expected drift after a spent look; the record of deviation 10 | Leave it failing; it is the record. The amendment names it, so the full-suite count reads correctly. Closure is covered by `tests/test_litev2_national_closure.py`. | — |
| D11 | **Disk cap:** `naip_chips` 8.0 GB plus `sentinel_runs/lite/cache` 11 GB. Two caches are superseded national-2 as-built ones: `train_5cb18a07fe39.npy` 2.76 GB and `val_a49bf622d75f.npy` 0.54 GB. Free disk is 142 GB. | `du`, `df` | Delete the superseded caches (about 3.3 GB) before any build. Keep `train_52e0873ef590.npy` (the 4-state freeze data pin). | lead confirms whether caches count against the 10 GB cap |
| D12 | **No dated novelty check for the hybrid designs:** `docs/novelty_checks/lite.md` dates from 2026-10-24 and covers the KD claim only, and its Scopus/Scholar pass is still owed | file read | Before any "novel" wording, write `docs/novelty_checks/lite_round3_<date>.md` from §4, with the queries listed. | — |

**Leaks.** The review found none for M7. The standing Test-S rule stays: 308 training pairings carry no KD term
(`a7349f26339f`), and the KD weight is 0. Round 3 adds three rules:
- **no Sentinel-2-input model is ever scored on any row of an M2 test-role water body, in any year;**
- WQP labels dated 2024 or later are read only inside M7's sealed look (§6.0);
- no M7 output feeds anything scored by M2.

---

## 4. Literature check, dated 2026-12-07

I have WebSearch and WebFetch. One helper agent ran the sweep, and its search budget ran out during the European-data
item. I then opened the load-bearing sources myself.

| Work | Task / sensor; split | Reported numbers | Code and licence; can it run on our split? | Tag |
|---|---|---|---|---|
| Deshmukh, Wilchek, Batarseh, *HydroVision*, arXiv:2509.01882 v2 (2025-09-03; "under peer review, IEEE J. Oceanic Eng.") | fixed USGS RGB cameras; DenseNet121 best | abstract: CDOM R² 0.89 [V]; turbidity R² 0.498, SSC R² NaN; the split is not stated by site [H] | repo `github.com/AI-VTRC/HydroVision` returns **HTTP 404** [V]. No weights. **Our HydroVision-style P3a/P3b stays the published re-run.** | [V]/[H] |
| DrivenData **CyFi** | cyanobacteria from Sentinel-2 + LightGBM | metrics in Dorne et al. 2024, SciPy [H] | **MIT**; **v1.4.0 released 2026-11-16** [V] (GitHub releases API); "retrained model" [H]. Inputs are lat/lon/date and it fetches Sentinel-2 itself [V/H], so it cannot take NAIP chips. **CyFi-style P2a/P2b stays.** Pin a version wherever we describe it. | [V] |
| Pahlevan et al. MDN (`BrandonSmithJ/MDN`) | Rrs → chl-a and others | — | **GPL-3.0** [V]; no 4-band option [H]; needs calibrated reflectance. **Not applicable** to 8-bit NAIP DN. | [V]/[H] |
| Prasad, Verma, Khan, *A Spatiotemporal Transformer for Satellite Retrieval of Lake Turbidity*, NeurIPS 2026 CCAI workshop | Sentinel-2 lake turbidity; four protocols up to another continent | no numbers on the page. Abstract: "Removing three coordinate inputs repairs it at no measurable domestic cost"; beats GBM, Dogliotti and Nechad out of continent | release claimed; no link on the page [V] | [V] |
| Sherf, Efrati, Rozman, Harel, arXiv:2510.24124 v2 (2026-05-04) | Sentinel-2 chl-a; "XGBoost regressor on 13626 matchup points" plus "a CNN residual stage trained on normalized residuals" | R² 0.69 → 0.79 [H]; random split [H] | no code [H] | [V] (abstract) |
| Hanly, Webster, Soranno et al. 2025, *LAGOS-US LANDSAT*, Sci. Data 12:1315 | random forest on Landsat; 13,756 lakes | out-of-bag variance explained: Secchi 63.7 %, turbidity 52.1 %, TSS 20.7 % | Zenodo 10.5281/zenodo.11110283; licence not stated | [H] |
| Xie et al. 2024, Drones 8:710 | consumer UAV RGB turbidity; validated on 22 sites in two other lakes | R² 0.845, RMSE 2.92 NTU | none | [H] |
| Vatitsi et al. 2026, Remote Sens. 18:347 | MicaSense; random 7:3 split; 48 samples | turbidity R² 0.70 | none | [H] |
| *Environmental limits of UAV multispectral ML*, Eur. J. Remote Sens. 2026 | UAV rivers, spatial blocks | turbidity CV R² negative on unseen reaches | ? | [S] |
| QAA-RGB (Pitarch & Vanhellemont 2021, RSE 265:112667; in ACOLITE); HydroColor (Leeuw & Boss 2018) | physics from broad bands | HydroColor turbidity median error 24 % [H] | ACOLITE open source [S]; needs calibrated reflectance | [S]/[H] |
| Foundation models | Clay v1.5: Apache-2.0, 632 M parameters, NAIP 4-band in pretraining. AnySat: MIT, NAIP RGB+NIR. Satlas aerial: RGB only. | **none reports a water-quality regression benchmark** | far over the 3 M budget; teacher or feature use only | [H] |
| **Data:** Planetary Computer `naip` | extent 2010-01-01 to 2025-12-31; per-state item queries: **2024 = 13 states (85,841 items), 2025 = 30 states (107,269 items)**; mixed GSD (0.6 m TX 2024, 0.3 m FL 2025) | — | free STAC and COG reads, no credentials; collection licence field "proprietary", AWS registry "Public Domain with Attribution" [H] | [V] (STAC API) |
| **Data:** Hub'Eau `qualite_rivieres/analyse_pc` since 2018-01-01 | France | turbidity (1295) 461,781; suspended matter (MES, 1305) 487,419; chl-a (1439) 206,008; Secchi-disk transparency (1332) 61,053 analyses | etalab-2.0 [H]. BD ORTHO: Licence Ouverte 2.0, IRC product exists, per-commune flight dates cover the RGB campaign only [H] | [V] (API counts) |

**Strongest published methods for our exact task.** No published method exists for 4-band, 0.3–1 m aerial or drone
imagery to Secchi, turbidity or TSS at held-out water bodies. The helper's NAIP × in-situ search (B6) found none [H],
and no paper reports MdSA on that setting. No published code runs on our split:
- HydroVision's repo is gone;
- CyFi and MDN need Sentinel-2 or calibrated reflectance.

The **published re-run** set therefore stays our faithful re-implementations, CyFi-style P2a/P2b and HydroVision-style
P3a/P3b. They are already registered on both validation blocks. No published number is comparable (different
sensors, splits and metrics), and none is quoted as a comparator.

**Novelty against the candidates.**
- **ANCHOR-CF:** the closest work is Sherf et al. (a residual CNN over XGBoost on feature vectors; unbounded; not
  cross-fitted; random split). No image CNN with a cross-fitted anchor, a bounded residual and a held-out-water-body
  test was found [H].
- **WaterMAE:** no NAIP or UAV-water self-supervised pretraining for regression was found [H]. The closest, DMCR
  (Pu et al. 2025, contrastive pretraining on Sentinel-2 tiles feeding a random forest), uses a random split [H].
- **DISTIL-Lite:** no satellite, physics or ensemble teacher distilled into an aerial or UAV water-quality student was
  found [H].
- **Set encoders over water pixels:** none found for water quality [H].

The 2026-10-24 Scopus/Scholar requirement is still open (D12).

---

## 5. Diagnosis: why Lite is not SOTA now

**Q: scene statistics, label noise or test power?** Mostly **power**, sitting on an **information ceiling**. Scene
statistics were never the lever, and label noise is plausible but unmeasured.

**5.1 Information, quantified on the same 1,310 Secchi rows.**

| Step | Secchi MdSA |
|---|---|
| train median | 100.97 (`18d0629989d8`) |
| band-ratio | 78.60 (`cee180372bbd`) |
| **colour GBM (GBM-RGBN)** | **46.74** (`d882e58fe100`) |
| **+ lat/lon/DOY** | **36.51** (`dfbd4e66ca9c`) |
| + 50 scene statistics (S6) | 36.52 (`8f2aa0c7c3db`) |
| TabPFN on the same features | 34.65 |
| + image residual without context (A3) | 34.31 |

- **Colour is worth about 54 points, location and season about 10, and everything after that at most 2.**
- Lite "kept losing" in v1 (48.9 against GBM+context's 36.5) because it lacked location and season. That was an
  information gap, and round v2 closed it.
- Scene statistics added nothing for the GBM on Secchi. They help turbidity (S5 110.2 → S6 97.4) and hurt TSS (95.3 →
  104.4).

**5.2 Capacity is not binding.**
- DenseNet121-parity, about 8 M parameters and 80 epochs, scores 36.09. That is worse than the 1.4 M hybrids.
- A1, a context-complete network with no anchor, scores 37.62, so the CNN does not even learn the colour-to-clarity map
  as well as a GBM (Grinsztajn et al. 2022, cited in the M7 architecture plan).
- No proposal below adds capacity.

**5.3 Test power is the binding constraint.**
- Secchi differences among the top nine arms have a median adjacent gap of **0.297**. The ensembling step alone moves
  a score by up to **1.523** (entry 22.3).
- Secchi MDE is about 6.6 on val and 8.2 on Test-N (§1.4).
- The turbidity lead over the strongest comparators (3.4–7.7) sits against an MDE of about 46 on Test-N and about 30 on
  TF25.
- **No available block can confirm what we can plausibly build.** This is the same finding as SENTINEL-Hydro's 73 %
  shared error variance, in another register.

**5.4 Label noise is a plausible ceiling, but not yet measured.** Contributing sources:
- every model's log-slope is 0.33–0.59, i.e. strong shrinkage (M7 architecture plan §1.2.4);
- Secchi training labels are paired at ±7 d and evaluation labels at ±1 d;
- NAIP time of day is unknown;
- a point sample is compared against a 30 m window;
- NIR is 8-bit and vendor-stretched near its floor.

**Phase-2 diagnostic D-1** (zero GPU, training rows only, registered) measures the floor. It is the MdSA between
replicate measurements: same water body, ≤ 7 d apart (Secchi) or same day (turbidity, TSS), different site or
sample. If replicate MdSA is about 30 %, the 34–37 band is at the floor and Secchi architecture work should stop for
good.

**5.5 Where the CNN carries information a GBM lacks, and how much survives the strongest comparators.**
- **Turbidity:** the context-free residual improves its own anchor by 17.7 (97.43 → 79.77). The CNN family beats
  colour-only GBMs by 19–33. Against the multi-target GBM (S8) and the GBM on our embedding (S11) the lead shrinks to
  4.6 and 3.4: **most of the spatial signal is recoverable by a GBM given multi-target pooling or CNN features.**
- **TSS:** CNNs beat every GBM by about 12 (A1 77.8 against S8 90.4 and S10 89.5), but the published-style DenseNet
  ties (78.1).
- **Out of domain:** context in the residual is harmful (`val_p2` slot 7 283.5, anchor 163.8, A3 137.3; descriptive,
  effective 2.7 water bodies). This agrees with Prasad et al. 2026 [V]: coordinate inputs create a location shortcut
  that fails under transfer.

**5.6 Bottom line.**
- At information parity Lite **ties** GBM-with-context. It does not lose.
- Its genuine extra information is spatial, it matters for turbidity and TSS, and the strongest comparators capture
  most of it.
- A label needs either (a) a block with several times more effective clusters than any we have, or (b) a task where
  Lite's edge **grows**: out of domain, where location shortcuts fail, or where unlabelled data adds information.
- TF25 delivers part of (a) for Secchi, and (b) is what candidates 2–4 test. **On present evidence, no route offers
  more than about 5 %.** That is stated before any result.

---

## 6. Proposals

### 6.0 Enabling block **TF25** (future NAIP cycle 2024–25). Zero GPU; build in phase 2 step 1

**Why it is unseen, powered and harder.**
- No model has seen any 2024–25 image or label: training stops at 2021 (`last_train_year`, N4), and the newest
  evaluation rows are 2023.
- It is a **new acquisition cycle**, with new vendor colour balance and mixed 0.3/0.6 m GSD. A deployed camera meets
  exactly this.
- Its unseen-water-body Secchi block has about 3× Test-N's effective clusters.

Practical reason, stated before any result: a drone model is used in years after its training data, in places it was
not trained on.

**Definition (fixed at lock, before any label value is read):**
- **Imagery.** Planetary Computer `naip` items with `naip:year` ∈ {2024, 2025}. Chips are 256², centred on the site,
  and read with the national build's code. Where GSD < 0.6 m, 2×2 block-average to 0.6 m before chipping (label-free;
  matches the dominant training GSD). Scene statistics are recomputed per item with the frozen
  `naip_scene_stats`.
- **Labels.** WQP harmonised QC-passed tables through `wqp_rule` only (D5). Sample dates run from 2024-01-01 to the
  last date of the local WQP snapshot, whose sha is pinned in the lock. Windows are the training windows: Secchi ±7 d,
  turbidity (NTU, NTRU, FNU), TSS, SSC and chl-a ±1 d. Secchi ±1 d is a pre-declared sensitivity analysis.
- **Water eligibility (label-free).** The national validity rule plus P2's dark-NIR rule: at least 50 m² of water
  within 30 m of the site. JRC-passing chips form a pre-declared stratum.
- **Roles, derived from frozen roles; no new randomisation.** Water bodies come from the frozen `water_body_groups`
  run over all Lite, P2 and TF25 sites.
  - `test_tf25`: water bodies with no national-2b `train`/`val`/`val_n` chip and no P2 site, more than 2 km from every
    training site.
  - `dev_tf25` (val, val_n and val_p2 water bodies) and `known_tf25` (training water bodies): **secondary strata
    scored only inside the look**. This way no 2024+ label is read before the look.
- **Excluded:**
  - the 729 reserved sonde sites;
  - M1 `sonde_split` test sites;
  - M6 Track-N test stations;
  - EW-v2 WY2024–25 test-role sites;
  - **every M2 orbit-v3 test-role water body**, because 2024–25 rows there are M2's headline cell;
  - Test-N and `test_p2` water bodies (keeps those reserved blocks independent);
  - the spent 4-state test water bodies, unless the lead rules them in as a stratum (N2b).
- **Floors per target** (written now): confirmatory if ≥ 200 chips in ≥ 60 water bodies with effective clusters
  ≥ 40; otherwise descriptive.
- **Lock.** The role list plus the shas of the item list and the WQP snapshot go to the registry
  (`lite_r3dec/tf25_lock`) before any chip is extracted, as in P2 §8.3.
- **Estimated size** (counts-only inventory, §A.3): Secchi ≈ 560–600 lake chips, turbidity ≈ 245–310, TSS ≈ 165–250,
  with FNU, NTRU and SSC each under the floor (descriptive). New disk ≤ 0.6 GB. CPU ≈ 10–15 h, network-bound.

### 6.1 Candidate 1 — **ANCHOR-CF on TF25** (rank 1)

**Architecture and what is new.**
- **Backbone:** MobileNetV4-Conv-S with the 48-channel FPN (about 1.40 M parameters, 1.08 GMACs per 512² tile, INT8
  about 2 MB; synthetic export figures).
- **Output:** a bounded residual on a **cross-fitted (out-of-fold) GBM anchor**, μ_t = a_t + κ_t·tanh(Δ_t/κ_t).
- **No context in the residual:** location, season and scene statistics enter **only** through the anchor.
- **Two counted arms:**
  - `r3dec_cf`: the frozen `context_free` checkpoints (anchor S6), with no refit;
  - `r3dec_cf_mt`: the anchor is S8, the multi-target GBM, which leads on turbidity. By the amendment's §5 definition,
    S8's extra inputs are out-of-fold S6 predictions, including its teacher-μ predictor, so it should need no
    Sentinel-2 input at inference. **Phase 2 verifies this in `litev2/tabular.py` before `cf_mt` is declared.** If S8
    does read teacher μ at inference, `cf_mt` is dropped rather than its anchor being changed.

**Falsifiable claim.** The image residual carries information that a cross-fitted parity GBM lacks (spatial structure
at 0.6 m), and that information survives a new acquisition cycle at unseen water bodies. **Prediction:** the residual's
gain over its own anchor on TF25 is at least half its validation gain (turbidity ≥ 8, Secchi ≥ 0.5), and no
context-carrying arm (slot 7) beats it out of domain.

**Ablation that switches the novelty off.**
- κ = 0, which is the anchor alone: S6 and S8, already frozen.
- Context back in the residual: slot 7, frozen.
- Both are scored in the same look; no new fit is needed.

**Data.** The national-2b training rows (unchanged; no refit of any comparator) and TF25.

**Comparators, fixed per target from national validation now, before any TF25 row exists.**

| Target | Strongest simple | Strongest published |
|---|---|---|
| Secchi | **S10 TabPFN** | **P3b (lr 1e-4)** |
| Turbidity | **S8** | **P3a (lr 3e-4)**, reported with its instability counts |
| TSS | **S10** | **P3b (lr 1e-4)** |

- S11 is an attribution control, not a gate. It is stacked on our own CNN embedding, so it is neither simple nor
  published (lead ruling N3).
- Every other frozen comparator is scored descriptively.
- **Matched ensemble control (X8):** the log-space mean of {S10, S8, P3b}. A Lite 3-seed ensemble is credited only
  against it. The carrier is INT8 seed 0 (DS-09).

**Statistics.**
- Paired water-body cluster bootstrap, B = 2,000.
- Holm over {Secchi, turbidity, TSS} × {simple, published}: **6 tests**, with every target pre-declared, so no target
  is chosen from validation.
- The CI must exclude 0.
- Every-seed rule.
- Budgets checked on the whole pipeline: parameters ≤ 3 M, INT8 ≤ 4 MB, ≤ 100 ms per 512² tile. The synthetic
  pipeline measured 1.58 M parameters and 3.03 MB.

**Test block and power.** TF25, with MDE₈₀ about 4.5–5.8 (Secchi), 28–31 (turbidity) and 19–22 (TSS).

**Caps and budget.**
- Cap: 2 counted arms × 3 seeds.
- GPU ≈ 2.3 h: `cf_mt` fit 3 × 0.35, its evaluation 0.25, and the TF25 look inference of about 25 frozen models about
  0.7 (TabPFN, DenseNets).
- CPU ≈ 20 h, including the TF25 build.
- **ETA ≈ 10 working days** from go: defects and amendment 2–3, TF25 build 2–3, fit and fence 1, freeze, review and
  look 2–3.

**Kill criteria.**
1. At lock, every target is below the floor: TF25 becomes descriptive and no label is possible.
2. **Validation fence.** Neither arm beats both fixed comparators on per-seed-mean point estimates for at least one
   target: no label look. The lead decides whether a powered descriptive look is still wanted.
3. Any export-parity or feature-parity failure on 2024–25 chips: stop, and record a deviation.

**P(label) ≈ 3–4 %.**
- Secchi is about 1 %: the per-seed validation margin against TabPFN has the wrong sign (+0.10).
- Turbidity is about 2–3 %: a 4.6–7.7 lead against an MDE of about 30.
- TSS is about 0.5 % for `cf`; `cf_mt` is unknown.

### 6.2 Candidate 2 — **WaterMAE-CF**: colour-preserving masked pretraining (rank 2)

**What is new.** The one lever a GBM cannot use: **unlabelled imagery**.
- **Objective:** SparK-style masked reconstruction, or a dense-mask MAE if sparse convolution is unavailable, on
  MobileNetV4-S.
- **Augmentation:** geometric plus ≤ ±5 % gain only. SimSiam failed because it was trained to ignore colour
  (M7 architecture plan §1.2.5).
- **Corpus:**
  - the existing 25 k SSL chips (3.6 GB, on disk);
  - the national-2b training chips;
  - **≤ 5 k new unlabelled 2024–25 water chips** from water bodies outside every evaluation and test role, every
    TF25 test water body and every buffer. That is domain-adaptive pretraining on the new cycle, using no test pixel.
- **Fine-tuning:** exactly `r3dec_cf`.

**Falsifiable claim.** SSL initialisation lowers error on the low-label targets (TSS, SSC, FNU) and narrows the
validation-to-TF25 degradation.

**Ablations.**
- The ImageNet-initialised twin, which is `r3dec_cf` itself.
- If and only if the main arm passes its gate: the same SSL without 2024–25 chips, which isolates cycle adaptation.

**Controls.** A GBM on the SSL embedding (16 principal components) as a parity check: if it ties, the gain is the
features, not the hybrid. Comparators, block and statistics are as in 6.1. This arm joins 6.1's cap and is selected by
the same rule.

**Budget and size.**
- New data ≤ 0.7 GB.
- GPU ≈ 4.4 h: pretraining 2 × 1.5 h chunks, plus fine-tuning 3 × 0.35 + evaluation 0.25. Add 3.0 h if the ablation
  is triggered.
- CPU ≈ 3 h.
- ETA +3 days, in parallel with the TF25 build.

**Kill criteria.**
- After chunk 1, held-out masked-reconstruction error is not at least 20 % below a per-chip mean-colour predictor
  (collapse or no learning).
- After fine-tuning, the per-seed mean is not better than `r3dec_cf` on at least 2 of 3 targets on national
  validation.

**P(label) ≈ 2–3 %.** Self-supervised gains at about 10 k labels are typically small. The cycle adaptation is the
untested upside.

### 6.3 Candidate 3 — **RiverLite on P2X** (rank 3, conditional)

**The harder task.** Rivers and streams that 10–20 m satellites cannot resolve, scored on the turbidity family (NTU,
NTRU and FNU unit-aware; TSS; SSC) at **unseen** river water bodies. This is the larger P2 that Q12 invited ("its own
stamped addendum, designed from counts only").

**Data.**
- New stream sites from WQP and NWIS outside every Lite build and the P2 lock.
- P2's label-free water rule.
- NAIP 2010–2025, using the P2 date rules.
- **Test and validation roles only.** Training stays national-2b ∪ `train_p2`, so no comparator is refitted.
- New disk ≤ 0.5 GB.

**Counts-only inventory, NAIP 2022–23 only, before any eligibility filter.** At stream sites outside every Lite build
and the P2 lock, more than 2 km from training:

| Target | Site-dates | HUC8 clusters | Effective clusters |
|---|---|---|---|
| NTU | 532 | 267 | 68 |
| TSS | 591 | 265 | 96 |
| FNU | 95 | — | 8 |
| SSC | 79 | — | 16 |

Across 2010–2025 this could plausibly reach about 400–600 test chips per target; that projection is unverified.

**Architecture and what is new.** ANCHOR-CF with **channel-aware water attention**:
- pooling logits are restricted to the dark-NIR water mask;
- they are modulated by a distance-to-bank encoding;
- plus a texture branch.

**Falsifiable claim.** The residual's gain concentrates where colour statistics are confounded: visible riverbed,
turbulence or shadow (texture stratum) and channels narrower than 31 px. **Ablations:** centre-window pooling (A5-type)
and a GBM given hand-made texture features. A WaterSet arm with bank-distance tokens is allowed as the third
configuration.

**Gate (written now).** Confirmatory only if ≥ 300 test chips in ≥ 100 water bodies with effective clusters ≥ 40 for
the turbidity family. Otherwise stop after counts.

**Statistics and comparators** are as in P2 §8.8, with the 6.1 comparator rule decided by the lead. Every comparator
is scored frozen: nothing is refitted, because P2X adds no training rows. X8 is as in 6.1.

**Cap, budget and outlook.**
- Cap: 3 configurations × 3 seeds.
- GPU ≈ 3.7 h; CPU ≈ 10 h.
- ETA +7 days after the gate.
- **P(label) ≈ 2.5 %** (gate about 0.4 × label about 6 %).
- `test_p2` should join P2X's test family only by a stamped decision made before any look. Otherwise its own
  descriptive look runs as pre-registered (§6.6).

### 6.4 Candidate 4 — **DISTIL-Lite**: distillation at scale, the H-G6 route (rank 4)

**Why it is here.** H-G6 needs "distillation improving over the no-teacher student" (H2). The Sentinel-2-teacher KD is
null (entry 17, branch 1; Test-A H2 `956bba98c8b9`), so **H-G6 is unattainable as things stand.** The old regime gave
teacher targets on 25 % of labelled chips (2,581 of 10,535), and the red-edge information is not recoverable from
4 bands.

**New regime.**
- **Teacher:** a cross-fitted ensemble (S10 + S6 + `context_free`). It is out-of-fold on training chips. On unlabelled
  chips it is a plain prediction, with no leakage.
- **Soft targets (μ, σ):** on about 40–50 k chips: training chips, the SSL corpus, and ≤ 5 k non-test 2024–25 chips.
- **No Sentinel-2 input anywhere**, so there is no Test-S surface.
- **Student:** `r3dec_cf`, with a fixed KD weight.

**Falsifiable claim.** The teacher's knowledge, spread over about 4× more chips, improves the deployable student over
its no-teacher twin on Secchi **and** on turbidity-or-TSS. This is a "noisy student" regime; trees saturate with data
sooner than CNNs do.

**Ablations and controls.**
- KD on labelled chips only (the old regime).
- A GBM trained on the same pseudo-labels (parity).
- **X8 = the teacher itself.** Any label gain is credited to ensembling unless the student beats it.

**Teacher gate.** The out-of-fold teacher must beat the student by ≥ 2 (Secchi) and ≥ 8 (turbidity) on validation.
Otherwise stop.

**Block, comparators and cap.** TF25, with the comparators, statistics and X8 of 6.1, plus the GBM trained on the
pseudo-labels. One configuration, counted in TF25's cap. The no-KD twin is `r3dec_cf`, so no extra fit is needed.

**Budget and outlook.**
- GPU ≈ 4.5 h: teacher inference about 0.8; student 3 × about 1.0 h at about 5× the data.
- CPU ≈ 4 h. ETA +4 days.
- New data: none beyond candidate 2's chips.
- P(scoped label) ≈ 1 % (X8).
- P(H2 on TF25) ≈ 20 %.
- **P(H-G6 TRUE) ≈ 3 %** if H1 must include the parity GBM for a location-aware carrier, which I recommend. It is
  about 11 % if H1 is against band-ratio and GBM-RGBN only, as in the frozen H-G6 text (ruling N3c).

### 6.5 Ranking

| # | Candidate | P(scoped label) | GPU-h | P per GPU-h | Other value |
|---|---|---|---|---|---|
| 1 | ANCHOR-CF on TF25 | 3–4 % | 2.3 | **≈ 1.5 %** | the powered unseen benchmark for the paper (Secchi differences resolved to about ±3) |
| 2 | WaterMAE-CF | 2–3 % | 4.4 (+3) | ≈ 0.6 % | the only test of unlabelled-data information |
| 3 | RiverLite on P2X | ≈ 2.5 % | 3.7 (after the gate) | ≈ 0.7 % | answers Q12; the drone use case |
| 4 | DISTIL-Lite | ≈ 1 % | 4.5 | ≈ 0.2 % | the only route to H-G6 (≈ 3–11 %) |

**Non-additive.** 1, 2 and 4 compete for **one** TF25 carrier, selected by the rule in 6.7. Overall P(at least one
label) ≈ **5 % (2–9 %)**.

**Recommended first allocation: candidates 1 + 2, about 7 GPU-h.** Candidate 3 follows its counts gate (CPU first).
Candidate 4 only if the lead wants an H-G6 attempt. **§8 supersedes this paragraph:** under ruling A3 the
probabilities above fall, and the recommendation shrinks to about 2.5 GPU-h.

### 6.6 Pending round-v2 and entry-21/22 arms: continue or kill

| Item | Call | Reason |
|---|---|---|
| `anchor_gate`, `gate_context_free`, `context_heads_only` | **kill** | premises lost (entries 21 and 22); A3 ≈ `context_free` |
| Sentinel-2-teacher KD in any arm | **kill** | null on two twins and on Test-A; replaced by candidate 4's regime if approved |
| ANCHOR-Set / WaterSet as a standalone arm | **kill** | inside every half-width nationally; survives only as a RiverLite configuration |
| CIR-Lite-R (P2 slot 7, gated) | **defer** | no calibration-gate evidence; Sentinel-2 targets must avoid M2 test-role lakes in every year; about 7 GPU-h at P ≈ 1–2 % |
| SparK init (P2 slot 8, deferred) | **continue** as WaterMAE (candidate 2) | the colour-preserving objective was never tested |
| P2 descriptive look of the P2 selection (A3, lowest `val_p2`) | **hold** until the P2X counts | if P2X fails its gate, run it as pre-registered (inference only, about 0.3 GPU-h) |
| National freeze and Test-N look (slot 8 A1) | **hold; do not spend in Round 3** | §8a cannot give "state of the art"; P(First-in-class) ≈ 1 %; Secchi MDE 8.2. Keep Test-N for a model that clears a fence. If the lead wants national closure, the frozen look costs about 0.5 GPU-h plus export work. |

### 6.7 Protocol items the amendment (entry 23) must fix before any new arm number exists

- **Selection unit (entry 22 §22.4.3):** the per-seed mean, with its range. Ties fall within the larger seed range
  and go to the smaller pipeline.
  - This does not change the order of the existing counted arms: `context_free` leads slot 7 on both units.
  - So it buys nothing for us, and the amendment says so.
- **Fence, then S (entry 21.3):** filter on the per-target validation fence against the fixed comparators of §6.1,
  then order by S. If no arm passes, there is no look for a label.
- **Comparators** fixed per target (§6.1); the X8 definition; S11 as an attribution control (lead's call).
- **TF25** definition, floors and lock (§6.0); the P2X gate (§6.3).
- **Kill rules** above.
- **D-1 diagnostic** registered before any TF25 chip exists.
- **Caps:** TF25 has 4 counted configurations (2 in candidate 1, 1 in candidate 2, 1 in candidate 4); P2X has 3.
  Every configuration is counted, including withdrawn ones.

### 6.8 Considered and not proposed

| Idea | Why not |
|---|---|
| France zero-shot (P3) | Removes the location shortcut, but in-domain the published image-only DenseNet (P3a, lr 3e-4: turbidity 87.45, TSS 82.20) already beats our location-free students (config 3: 93.22, 94.08). IRC flight dates are unverified [H], and it needs an M5-F/M2 ruling. Expected edge ≈ 0. |
| A label scoped to "on-device models" (dropping TabPFN and DenseNet) | Chosen after seeing that they bind: comparator shopping, and contrary to X6 (TabPFN mandatory) |
| Larger backbones, or a foundation encoder as the student | Capacity is not binding (§5.2); Clay is 632 M parameters [H] |
| More Secchi architecture work on Test-N | MDE 8.2 against differences ≤ 2 |
| In-scene reference-lake calibration | Test lakes have no same-DOQQ training lake by construction of the 25-km blocks |
| Change-detection task (within-lake ΔSecchi) | Unmeasured within-lake signal; NAIP year-to-year radiometry does not cancel |

---

## 7. Needs from the lead or the user

| # | Decision |
|---|---|
| N1 | **Go/no-go and GPU** per candidate. Recommended after A3 (§8): the TF25 build (CPU) plus candidate 1, about 2.5 GPU-h on home GPU 9. Candidate 2 (+4.4) only as a science test. Candidate 3: counts on CPU, then park. Candidate 4 only for an H-G6 attempt. |
| N2 | **TF25 rulings.** (a) Defining an M7 test block on WQP rows dated 2024 or later. M2's protocol protects "every row from 2024 onward" for its own work. M7 proposes to read them only inside its sealed look, exclude every M2 test-role water body, and never score a Sentinel-2-input model on any of them. (b) Whether to include the spent 4-state test water bodies as a stratum (new rows, not the spent rows). (c) Whether to exclude Test-N and `test_p2` water bodies (default: exclude). (d) The exclusion list and floors of §6.0. **M2, M1/EW-v2 and M6 to be notified.** |
| N3 | **Comparator rule.** (a) "Both strongest" per target (brief) versus "every member of C" (P2 §8.8). (b) S11 as an attribution control or a gate. (c) For H-G6: whether H1 must include the parity GBM for a location-aware carrier. (d) Handling of P3a lr 3e-4 instability. (e) **Whether the faithful re-implementations P2a/P2b and P3a/P3b satisfy A5**, since no opened published code runs on our split (§8). (f) **The committed effect sizes of §8 under A3** (Secchi 3.5; turbidity 8; TSS 8). |
| N4 | **Selection unit:** per-seed mean (§6.7), decided now on design |
| N5 | **Disk:** delete superseded caches (about 3.3 GB, D11), and confirm whether caches count toward M7's 10 GB cap. New data planned ≤ 1.8 GB in total (TF25 0.6, SSL 0.7, P2X 0.5). Free disk is 142 GB. |
| N6 | **Shared code:** only the W6 shared WQP loader fix and manifest stamps (lead). All Round-3 code is M7-owned (`sentinel/models/litev2/`, `scripts/`) and released under L-5 code-state rows. |
| N7 | Commission the **independent review of the litev2 code paths** (D9) before the first fit |
| N8 | **Licence row** for NAIP 2024–25 via Planetary Computer: no credentials, no download over 1 GB. The collection metadata says "proprietary"; USDA/AWS say public domain [H]. |
| N9 | OK to read the sealed Test-A artefacts for D2/D3 (descriptive rows only), to edit RESULTS.md (D1), and to chmod (D6) |

No git commits. `keys.env` is never read.

---

## 8. Alignment with the lead's cross-cutting rulings (`LEAD_RULINGS_ROUND3_20261207.md` §A)

The lead's rulings file appeared at 16:00 EST, after §0–§7 were drafted, and I read it then. **Disclosure on ordering
(A3):** the planning MDEs in §1.4 existed before I chose the effect sizes below. I chose those effects by a fixed
principle (about 10% relative, and above the measured noise), not from the MDEs. The lead may set them independently.

**A2 (balanced estimand for new blocks).**
- TF25's primary estimand is a **macro-average over units**, with equal unit weights.
- **Unit:** the frozen `water_body_groups` water body for lakes; water body × HUC8 for flowing waters.
- The natural row-weighted MdSA is reported beside it with equal prominence, and both must have the same sign.
- Inference: cluster bootstrap over units, B ≥ 10,000.
- Justification from counts only: a few water bodies hold many rows. For example, `known_tf25` Secchi has 1,259
  site-dates in 379 clusters, with effective clusters 42.8.

**Planning MDE at icc = 1.0** (n = number of units; references as in §1.4):

| Block | Units (estimate) | Secchi | Turbidity | TSS |
|---|---|---|---|---|
| TF25 | Secchi lakes about 250–350; turbidity about 125–160; TSS about 77–114 | **3.4–4.0** | **20–23** | **12.5–15** |
| P2X (turbidity family) | about 100–150 | — | about 21–25 | — |

For comparison, Test-N keeps its stamped estimand.

**A3 (committed effect sizes), proposed for entry 23.**

| Target | Committed effect (MdSA points) | Justification |
|---|---|---|
| Secchi | **3.5** | About 10% of the parity-learner level (about 35). Above the measured spread of parity learners (34.3–36.5, so 2.2) and the selection-unit swing (1.52, entry 22.3). |
| Turbidity | **8** | About 10% of about 80. Equal to the measured spread among the strongest turbidity learners (79.8–87.9). |
| TSS | **8** | About 10% of about 78 |

Consequences:
- **TF25 Secchi is a labelled track only if the lock count gives at least about 325 lake units**, because
  MDE ≤ 3.5 needs u ≥ 92·(6.57/3.5)². My estimate is 250–350, so roughly even odds.
- **TF25 turbidity and TSS, and every P2X target, are descriptive only.** Their MDEs of 12.5–25 exceed 8.
- I do not propose raising the committed turbidity or TSS effect to pass this test. That would be the forking path
  that A3 exists to block.

**Revised P(label):**

| Item | P(label) |
|---|---|
| Candidate 1 | ≈ 1%: P(Secchi track eligible) about 0.5 × P(a true Secchi edge ≥ 3.5 over TabPFN) about 2%, since validation shows about 0 |
| Candidate 2 | ≈ 0.5–1% |
| Candidate 3 | 0 (descriptive) |
| Candidate 4 | ≈ 0 as a label. H-G6 is a hypothesis, not a label; P(H-G6) stays about 3–11% if a powered H1 block is accepted. |
| **Overall** | **≈ 1% (0.5–3%)** |

**Revised recommendation.**
- **About 2.5 GPU-h:** the TF25 build plus candidate 1.
  - It gives the paper a powered, unseen, future-cycle benchmark of every frozen Lite model and comparator, with
    equivalence-style bounds of about ±3 MdSA on Secchi.
  - It keeps the one labelled endpoint that A3 still allows.
- **Candidate 2** (about 4.4 GPU-h) only if the lead values the unlabelled-data information test for its own sake.
- **Candidates 3 and 4:** counts or gates only. Park them unless the lead wants an H-G6 attempt.
- **GPU-h is better spent on workstreams with higher P.**

**A5 (published comparator from code we have opened).** For M7 no opened code runs on our split:
- HydroVision's repo returns 404 [V];
- CyFi is MIT but needs Sentinel-2 [V];
- MDN is GPL-3.0 and needs calibrated reflectance [V].

The only published-method comparators are our faithful re-implementations, CyFi-style P2a/P2b and HydroVision-style
P3a/P3b. **Ruling needed (N3e):** do they satisfy A5? If not, no M7 track can earn a label in Round 3.

**A6.** Only [V] sources support any comparator or kill in this plan: HydroVision 404, CyFi licence and inputs, MDN
licence, Prasad et al., Sherf et al., Planetary Computer STAC, and the Hub'Eau counts. Every [H] and [S] item is
`[UNVERIFIED]` in the A6 sense, and none supports a kill.

**A7 and A8.**
- Every new row comes from a script under `scripts/` or `sentinel/`, inside `TrainingRun`. That fixes D4 going
  forward.
- M7's home GPU is **9**.
- All jobs are ≤ 2 h: SSL chunks 1.5 h; DISTIL-Lite student seeds about 1 h each; the TF25 look is chunked per model
  group.
- At most 4 concurrent CPU jobs.

**A9.** D1 is redirected: M7 drafts `docs/plans/round3/M7_results_backlog.md` (round v2, the entry-21/22 round, and
the D2/D3 rows once registered), from registry ids only, for the lead to merge.

---

## Appendix A. Counts-only inventory method (2026-12-07; regenerate under `scripts/` and register in phase 2)

**A.1 Registry.** I parsed `results/registry.jsonl` (92,109 rows, last write 2026-11-14 23:21) for workstreams `lite`
and `M7-lite`. Every quoted id was re-read. There are no `lite_national_test*` or `lite_p2_test*` rows.

**A.2 Roles and clusters.** Inputs were `labels_national2b.parquet` (columns read: ids, water body, site class,
year, state, `n_*` result counts) and `lite_split_national2b.json` (roles).
- Presence means `n_target` > 0. No value column was read.
- A water body's block uses `sentinel.eval.splits.spatial_blocks` (25 km) on the water body's mean coordinates. The
  block's origin comes from the frozen block-role maps of the 4-state, national-1, national-2 and national-2b splits.
- Distances use `nearest_distance_km`.

**A.3 TF25 and P2X.**
- **NAIP side:** Planetary Computer STAC metadata only (id, date, bbox) for every state-year 2022–2025: 410,222
  items.
- **WQP side:** site, coordinate, class, HUC8, date and depth columns (surface rule: depth ≤ 1 m or unknown, except
  Secchi), restricted to lake, stream, estuary and wetland classes, CONUS, and excluding the 729 reserved sites.
- **Matching:** a sample matches when the site lies inside an item footprint and |date − acquisition| ≤ the window.
- **Classes:** taken from national-2b and P2 roles, with "new" meaning more than 2 km from every training site.
- **Clusters:** national-2b water body; otherwise HUC8 for streams; otherwise a 0.02° cell. This is coarser than the
  frozen `water_body_groups`, so effective clusters are **over-estimated**.
- **Deflators** were calibrated on NAIP 2022–23, where both sides exist: built chips ÷ naive matches = Secchi 0.81,
  turbidity 0.47, TSS 0.37. These include the JRC filter; P2's eligibility rule would keep more on streams.

**Raw TF25 unseen counts, before deflation and before Test-N water bodies are removed:**

| Target | Site-dates | Lake | Clusters | Effective |
|---|---|---|---|---|
| Secchi ±7 d | 1,119 | 743 | 660 | 274.5 |
| Secchi ±1 d | 203 | — | — | 95.2 |
| NTU | 523 | — | 265 | 131.2 |
| TSS | 447 | — | 207 | 91.5 |
| FNU | 81 | — | — | 18.1 |
| SSC | 56 | — | — | 20.4 |
| chl-a | 79 | — | — | 30.1 |

`known_tf25` Secchi ±7 d: 1,259 site-dates. `dev_tf25`: 393.

**Caveats.**
- The water-body grouping is approximate.
- M2 test-role lakes, M1 test sites, M6 Track-N stations and EW-v2 sites are **not yet excluded**, so the real block
  is smaller.
- The 2025 WQP year is about 70 % as complete as 2024. These are estimates for planning only.
