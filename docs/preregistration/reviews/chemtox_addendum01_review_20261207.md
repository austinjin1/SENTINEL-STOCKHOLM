# M4 SENTINEL-Toxin — independent review of round-3 addenda 01 and 02 (2026-12-07)

**Reviewer:** independent code reviewer, commissioned under **P3-1 step 4** of
`docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part3.md` (which replaces the S5 pre-fit gate of
`docs/preregistration/chemtox_round3_lead_rulings.md`).

**Under review.**

| entry | registry row | files | status |
|---|---|---|---|
| `docs/preregistration/chemtox_round3_addendum_01.md` | `ad6af09e7e45` (2026-12-08T03:37:43Z) | 23 | pre-review |
| `docs/preregistration/chemtox_round3_addendum_02.md` | `d92d86e24de6` (2026-12-08T03:52:50Z) | 29 | pre-review |

**Governing texts read in full:** `chemtox_round3_amendment.md` (`e37a1d32…`, stamped),
`chemtox_round3_lead_rulings.md` (`433ca0fb…`, S1–S9), `LEAD_RULINGS_ROUND3_20261207_part3.md`
(P3-1), both addenda, `chemtox_arch_v2_lead_rulings.md` (`553be413…`),
`docs/records/chemtox_c2_deviation_2026-12-07.md`, `docs/records/chemtox_c2_result_2026-12-07.md`.

**Method.** Read-only. Nothing in the repository was edited except this file; no registry row was
written and nothing was fitted. Everything asserted below was re-derived independently with
`/home/bcheng/miniconda3/envs/sentinel2/bin/python -B` under `CUDA_VISIBLE_DEVICES=""`, in a
scratchpad, from the pinned inputs. **No label value of `T1_test`, `T6a_test`, `T6b_test`, `T7` or
`T8` was read at any point.**

---

## Verdict: **PASS WITH FIXES**

The technical core is sound and I reproduced it bit for bit: the T7/T8 draw is label-free,
deterministic and byte-identical on re-execution; the C2 fold-leak fix is correct and its per-fold
counts re-derive exactly (GF-8); the S3 unit-space fix is correct and the 46,679-row bug it caught
is exactly reproducible. No label leak, no invalid block, no contaminated exclusion.

The fixes below are nevertheless required. Three of them (**F1**, **F2**, **F3**) concern code that
is **running now**, and one (**F1**) makes a declared, stamped ablation measure something other
than what the amendment says it measures.

**Required before the lead stamps either entry**

| # | Fix | Severity |
|---|---|---|
| **F1** | `p1_ladder_A1` is **not** the point-target ablation amendment §4 declares: it optimises the same Tobit likelihood as A3. `as_point_targets` is dead code. **A1 must not be allowed to run until fixed.** | BLOCKING |
| **F2** | **55.9 % of nominal NOEC/LOEC brackets are inconsistent** (12,333 of 22,054) and each silently loses its upper bound; only 9,721 survive as two-sided. 80 % of the failures are **within a single study**, so `CELL_KEYS` does not identify one latent — P1's founding premise. Re-derive the cell key; have the lead rule on it and on the merge rule. | BLOCKING |
| **F3** | Amendment §1's "cumulative-`softplus` chain — NOEC ≤ MATC ≤ LOEC … NOEL ≤ LOEL" is **not implemented**. The ordering is obtained another way (arguably better). It needs a declared deviation and a lead ruling that §1 is satisfied. | HIGH |
| **F4** | The declared mechanical-parity gate does not exist: `ARMS.assert_parity` is called only by its own tests. No runner "refuses to score". | HIGH |
| **F5** | All 192 `chemtox_arch_v3_select` rows pre-date the code-pin entry and carry neither `extra.pre_review` nor `extra.codepin_sha256`, contrary to P3-1 steps 1 and 3 — yet addendum 01 §5 claims them. | HIGH |
| **F6** | `chemtox_round3_addendum_01.md:70` pins the MMoE runner at the wrong sha256. | HIGH |
| **F7** | Both code-pin entries omit files the round-3 code reads or executes; four executed modules are pinned **nowhere**, including the module that defines the fold boundaries and the one that defines the grid (GF-2). | MEDIUM-HIGH |
| **F8** | `--codepin-sha` is accepted unvalidated by both runners. | MEDIUM-HIGH |
| **F9** | The development metric scores censored rows as exact points (3.1–8.0 % of each P1 dev-validation side). | MEDIUM |
| **F10** | `round3.build_universe` has one counted assertion, not the four the amendment and the module docstring both promise. | MEDIUM |
| **F11** | Both code-pin rows are registered with `model="chemtox_round3_addendum_01"`; the addendum-02 row is mislabelled as 01. | MEDIUM |
| **F12** | `trident2_reimpl.py:36-40` still declares a frozen-MoLFormer encoder that addendum 02 §5 S2 has removed. | LOW |

**Accepted as correct, no action:** the frozen T7/T8 blocks and `BLOCKS.json`; the C2 fix
(`arch_v3_aux.py`) and the 192 re-run values; the S3 unit-space fix; the MMoE's row and feature
parity; the decision to stop the MMoE queue; the decision to drop the pretrained embedding;
the decision to retrain TRIDENT-2 from source.

---

## 1. What I re-derived, and what it showed

### 1.1 The T7/T8 block builder — clean

`scripts/eval/chemtox_round3_build_blocks.py`, `sentinel/models/chemtox/round3.py`.

* **Label-free.** `round3.build_universe` reads `log10_conc_mol_L` only through `.notna()` as a
  usability mask (`round3.py:120-121`) and drops the column before returning
  (`round3.py:123-124`). The builder writes every column except that one
  (`chemtox_round3_build_blocks.py:105-106`). I listed the columns of both balanced parquets: no
  target, no label-derived column. `censored` is all-`False` in both blocks and `censor_kind` takes
  only `''` and `'approximate'` — a measurement-quality flag, not a bound.
* **Seed 20261207, deterministic.** I re-executed the draw from the pinned module and re-wrote the
  four parquets to a scratchpad. **All four sha256 match the frozen files and `BLOCKS.json` byte for
  byte** (`ad058bcf…`, `b7634020…`, `9fd5729b…`, `b639da0c…`).
* **Unit definition matches §5.** `round3.assign_units` calls the pinned
  `arch_v2.holdout_units(arch_v2.cluster_chemicals(…, cutoff=0.4))` — ECFP4 (Morgan radius 2, 2048
  bits, `arch_v2.py:101`) Butina at Tanimoto distance 0.4, connected components over
  (`t1_cluster`, `parent_key`). Re-derived: **2,508 clusters → 2,369 units**, largest 15,343 rows
  (6.87 %), median 8. Exactly §5.
* **Shares and caps.** T7: `int(round(0.30 × 2369))` = **711** units, cap 10, realised max 10/unit.
  T8: 1,224 species with ≥ 5 rows, `int(round(0.40 × 1224))` = **490**, cap 5, realised max 5/unit.
  `result_id` is unique across the universe, so the `isin`-based draw cannot exceed a cap.
* **Exclusions — complete, verified by set membership rather than by counter.** Of the universe's
  223,352 `result_id`s: **0** are sealed arch-v2 ids (26,718 declared), **0** are spent prospective
  ids (11,437), **0** are spent ADORE ids (28,265), and **no** row carries any of T2's six reserved
  classes. The three id sets are pairwise disjoint.
* **MDEs recomputed** with my own implementation of the declared formula
  `z·s·√(1−ρ²)·√(Σ nᵤ(1+icc²(nᵤ−1)))/N` at s = 1.2, ρ = 0.9, α = 0.05:

| block | estimand | units | rows | icc 0.0 | icc 0.5 | **icc 1.0** | ≤ 0.05 |
|---|---|---|---|---|---|---|---|
| T7 | balanced k = 10 | 711 | 4,625 | 0.0151 | 0.0257 | **0.0444** | yes |
| T7 | natural | 711 | 67,012 | 0.0040 | 0.1445 | 0.2889 | no |
| T8 | balanced k = 5 | 490 | 2,450 | 0.0207 | 0.0293 | **0.0463** | yes |
| T8 | natural | 490 | 55,567 | 0.0043 | 0.1686 | 0.3371 | no |

  Both primary estimands clear the committed effect of 0.05 at icc 1.0, so **T8 does not revert to
  descriptive** — confirmed. T8 balanced is exactly `1.0253/√490` = 0.0463 because every unit holds
  exactly 5 rows; T7's 0.0444 correctly exceeds the equal-size `1.0253/√711` = 0.0385 because its
  units are unequal.

### 1.2 The C2 fold-leak fix — clean, counts re-derived (GF-8)

I re-implemented the per-fold cut from scratch — calling the pinned pure `arch_v2.auxiliary_rows`
and my own fold logic, not `arch_v3_aux` — and built the pool myself from the pinned split.
**All eight per-fold counts match the stored reports and the registry exactly:**

| fold | before | chemistry cut | cell cut | band cut | **fold-clean** | derived units | val units | also in train |
|---|---|---|---|---|---|---|---|---|
| T1/G0 | 121,678 | 29,232 | 0 | 0 | **92,446** | 323 | 323 | 0 |
| T1/G1 | 121,678 | 35,401 | 0 | 0 | **86,277** | 319 | 319 | 0 |
| T1/G2 | 121,678 | 26,150 | 0 | 0 | **95,528** | 325 | 325 | 0 |
| T1/G3 | 121,678 | 29,900 | 0 | 0 | **91,778** | 326 | 326 | 0 |
| T6/S1 | 45,661 | 1,000 | 6,314 | 10,509 | **27,838** | 150 | 711 | 561 |
| T6/S2 | 45,661 | 182 | 2,441 | 6,904 | **36,134** | 85 | 684 | 599 |
| T6/S3 | 45,661 | 1,520 | 8,873 | 16,202 | **19,066** | 204 | 816 | 612 |
| T6/G2xTOP | 45,661 | 8,477 | 0 | 13,944 | **23,240** | 173 | 173 | 0 |

* **Can a validation-fold unit's chemistry reach a training or auxiliary set?** On T1 and on
  `G2xTOP`: **no** — after the cut, **zero** surviving auxiliary rows share a `test_cas`, and zero
  share a hold-out unit, with any validation row. On T6's S1/S2/S3 the chemistry **is** present by
  design (17,469–29,163 rows share a CAS with a validation row); those folds hold out a *duration
  band* with the chemistry deliberately seen on both sides, and the leak channel there is the exact
  cell (rule 2) and the held-out band (rule 3), both of which cut. The reasoning at
  `arch_v3_aux.py:32-41` is correct and the `units = val_units − train_units` derivation is the
  right conservative shape: on T6 it still removes the 85–204 units the duration banding
  incidentally holds out entirely.
* **The degenerate-map failure mode I went looking for does not exist.** `arch_v3_aux` reads the
  cluster table with `dtype={"test_cas": str}` (`arch_v3_aux.py:219`) while the pinned guard reads
  it with default parsing; had the two disagreed, an unmapped CAS would survive the cut *and* pass
  `assert_clean`, which shares the same blind map. I checked: both parses give **identical** key
  sets (3,210 CAS), and `arch_v2.auxiliary_rows:641-643` has already dropped every row whose
  chemistry is absent from the split, so **0** auxiliary rows reach the fold filter unmapped.
* `counters_differ_across_folds` **is** wired into production, at
  `scripts/train/chemtox_arch_v3_rerun.py:103`, and raises out of the `TrainingRun`.
* **GF-7 append-only holds.** All 192 superseded `chemtox_arch_v2_select` R3 rows are still
  present; all 192 v3 rows carry a distinct, resolvable `supersedes`, and every one targets the
  matching (split, model, config_index) cell. Zero mis-targeted.
* **GF-4, reproduced.** T1 best-config fold-mean **1.3057** against a predicted 1.15–1.30, and
  R3 − `lightgbm_noemb` = **+0.0977** against a predicted ±0.05. Both halves missed.
  `docs/records/chemtox_c2_result_2026-12-07.md` reports both misses accurately and draws the right
  conclusion; it is the most honest document in this bundle.

### 1.3 Pin integrity

* All **28** repo files and all **6** non-null data files pinned by `chemtox_arch_v2_pins.json`
  re-hash correctly; all 28 repo files are 0444. `protected_labels_v2.parquet` is the one tolerated
  `null` and does not exist.
* Addendum 02's entry: **29 of 29 files re-hash correctly, no drift.**
* The pinned v1 `ecotox_aquatic.parquet` is untouched (`beec1f81…`, 0444, mtime 2026-10-22). **No
  `ecotox_aquatic_v2.parquet` exists**, and no `ecotox_aquatic_v2` builder and no D3 `censor_kind`
  loader exist in the tree — correctly deferred to a later addendum, so item 5 of my brief has
  nothing to review. The §5 re-issue trigger has not fired: every count in amendment §5 matches the
  frozen build exactly.
* `scripts/eval/chemtox_arch_v2_build_protected_labels.py` — a **label-reading** script — is pinned
  inside a pre-review round-3 entry. I verified it is fail-closed: no per-block `FREEZE`, no
  `chemtox_arch_v2_freeze_shas.json`, no lead registry row, and `protected_labels_v2.parquet`
  absent. It cannot run. It is still an odd member of this entry.

---

## 2. Findings

### F1 — BLOCKING. `p1_ladder_A1` is not the ablation the amendment declares

`sentinel/models/chemtox/ladder.py:320` and `ladder.py:364-371`;
`sentinel/models/chemtox/ladder_data.py:223-231`.

Amendment §4 defines **A1** as *"point targets + endpoint one-hots … the TRIDENT-2 / Wu / R3 form
— is the interval doing anything?"*, with the reading rule *"if A1 lands within the block's MDE of
A3, the mechanism is not what is working and the write-up says so"*. Addendum 02 §2 repeats it.

The code does not do that. For `mode == "A1"`, `fit_ladder` calls

```python
iv = LD.build_intervals(train, collapse_cells=(mode != "A1"), exact_only=(mode == "A0"))
```

so bound-only rows keep `kind` 1/2 — and `loss_of` branches away only for `A2`:

```python
def loss_of(out, lo_b, hi_b, c_b):
    if cfg.mode == "A2":
        return hinge_loss(out["mu"], lo_b, hi_b, c_b)
    base = tobit_nll(out["mu"], out["log_sigma"], lo_b, hi_b, c_b, cfg.sigma_floor)
```

**A1 therefore optimises exactly the same censored Gaussian likelihood as A3.** The function that
would make it a point-target arm, `ladder_data.as_point_targets`, is **called nowhere**, is absent
from `ladder_data.__all__`, and survives only as a docstring reference at `ladder_data.py:103`.

What A1 actually isolates is "latent + duration law + ACR chain + cell collapse" versus "one
unconstrained head". The question *"is the interval doing anything?"* is, under this
implementation, answered by **A0** alone. Kill rule 2 ("A1 within the block MDE of A3 → no
mechanism claim") would fire or not fire on the wrong comparison.

The test suite does not catch it: the only A1 test, `tests/test_chemtox_ladder.py:226`
(`test_A1_has_no_latent_or_duration_law_path`), inspects the **network**, never the target
construction or the loss.

*Affected rows:* **none yet** — only `p1_ladder_A3` has registered (6 rows, 3 per track). But
`ARMS` at `scripts/train/chemtox_round3_p1.py:52` includes `p1_ladder_A1` and the live queue will
reach it. **A1 should be removed from `--arms` until this is fixed**, and any A1 row written before
the fix must be superseded.

### F2 — BLOCKING. The inconsistent-bracket rate exceeds the two-sided rate, and every such cell silently loses its upper bound

`sentinel/models/chemtox/ladder_data.py:181-220`, specifically `:194-203`.

`_collapse` merges a cell's bound-only rows by taking the **tightest** bounds — `max` over all
lower bounds and `min` over all upper bounds — and when the result is inconsistent
(`lo >= hi`) it widens to one-sided by discarding the upper bound:

```python
if np.isfinite(lo) and np.isfinite(hi) and lo >= hi:
    rep["inconsistent_brackets"] = rep.get("inconsistent_brackets", 0) + 1
    hi = np.inf
```

The realised rates, read from the six live `chemtox_round3_t7/t8_select` rows'
`extra.detail.interval_report`:

| track/fold | two-sided cells | **inconsistent brackets** | ratio |
|---|---|---|---|
| T7/F0 | 4,689 | **6,086** | 1.30 |
| T7/F1 | 3,898 | **4,749** | 1.22 |
| T7/F2 | 5,131 | **6,851** | 1.34 |
| T8/F0 | 4,369 | **6,687** | 1.53 |
| T8/F1 | 3,747 | **4,903** | 1.31 |
| T8/F2 | 5,126 | **7,318** | 1.43 |

So **more nominal brackets are discarded than survive**. I measured the whole round-3 universe
(censored rows included, the configuration P1 fits) by reproducing the collapse independently:

| | cells |
|---|---|
| cells carrying any bound | 58,577 |
| **nominally two-sided** (a NOEC-side **and** a LOEC-side bound) | **22,054** |
| of those, **inconsistent** (`max NOEC ≥ min LOEC`), reduced to a one-sided lower bound | **12,333 (55.9 %)** |
| **surviving as a usable two-sided interval** | **9,721** |

Observations by kind: 39,223 exact, 36,715 lower, 12,141 upper, **9,721 both**, at a censored
fraction of 0.5989 — the fraction matches what the live rows report.

Three consequences.

1. **The amendment's bracket count is a count of *nominal* brackets, and 56 % of them do not
   survive.** Amendment §5's *"25,957 cells covering 152,517 rows (68 %)"* corresponds to my
   nominal 22,054 (the small difference is the censored rows and the `effect_norm` component of the
   cell key). The number that matters for P1's claim — cells that actually yield a two-sided
   interval observation — is **9,721, i.e. 44 % of the nominal count**. The write-up must not carry
   "68 % bracketed" unqualified. The Svensson-threshold argument (addendum 02 §2, "roughly double
   the ~35 % threshold") rests on the censored *fraction*, not the bracket count, and survives
   intact.
2. **The resolution is directional, not neutral.** Dropping the upper bound and keeping
   `max(NOEC)` moves every one of 12,333 observations' admissible θ range upward without bound.
   Alternatives — keep the loosest consistent pair, collapse to an exact MATC-like midpoint, or
   drop the cell — are not considered in the addendum. At 12,333 cells this is a first-order
   modelling decision, not an edge case.
3. **The cause is the cell key, not cross-study pooling — which is worse.** I expected pooling
   across references to be the culprit (`max` over one study's NOEC against `min` over another's)
   and it is **not**: of the 12,333 inconsistent cells, **9,885 (80.2 %) come from a single
   `reference_number`**, mean 1.31 references per cell, against 1.07 for the consistent ones. So
   within one study, at one `(test_cas, latin_name, duration_h, effect_norm)`, the reported NOEC
   routinely meets or exceeds the reported LOEC. That means
   `CELL_KEYS = (test_cas, latin_name, duration_h, effect_norm)` (`ladder_data.py:63`) **does not
   identify one latent threshold** — it merges rows that are not observations of the same θ
   (different measured responses, different concentration series, or a coarser `effect_norm` than
   the endpoint pair requires). Since "one latent per cell" is P1's founding premise
   (amendment §1), the cell key needs re-deriving, and the 55.9 % inconsistency rate is the
   evidence that it is currently wrong.

Addendum 02 §2 states the rule ("widened to the one-sided bound the data supports and counted,
never silently repaired") but gives no magnitude. At this magnitude the lead must see the numbers
and rule on both the cell key and the merge rule before any of this becomes final.

*Affected rows:* all 6 live `p1_ladder_A3` rows record the counters, so the magnitude is on the
record. If the merge rule changes, those rows must be superseded.

### F3 — HIGH. Amendment §1's cumulative-softplus ordering chain is not implemented

`sentinel/models/chemtox/ladder.py:202-234`.

Amendment §1 declares *"a declared ordering that holds **by construction** through a
cumulative-`softplus` chain — **NOEC ≤ MATC ≤ LOEC** within a cell, **NOEL ≤ LOEL**, and chronic ≤
acute via a non-negative acute-to-chronic offset"*.

What `LadderNet` implements:

* **chronic ≤ acute**: yes, exactly as declared — `acr = softplus(u_acr(z))`,
  `mu_acute = theta + acr` (`ladder.py:227-231`), and `ordering_holds` checks it
  (`ladder.py:236-239`, enforced at `ladder.py:400-403` for every mode but A1/A4).
* **NOEC ≤ MATC ≤ LOEC and NOEL ≤ LOEL**: **no chain exists.** There is no cumulative softplus and
  no per-endpoint level at all. The module argues instead (`ladder.py:11-12`, addendum 02 §2) that
  NOEC and LOEC are *bounds on* θ so "there is nothing to violate".

That argument is correct and arguably a better design than §1's. But it is **not what §1 says**,
and two things follow that the addendum does not address:

* **MATC has no relation to its own cell's NOEC/LOEC.** MATC is modelled as an exact observation
  of θ (`ladder_data.py:58`) and `_collapse` keeps exact rows separate from the merged bound
  (`ladder_data.py:190, 218-219`). So "NOEC ≤ MATC ≤ LOEC" is not imposed, not checked, and not
  reported. Since MATC *is* the geometric mean of a NOEC and a LOEC, it is in fact the one place a
  within-cell ordering is available for free.
* **NOEL/LOEL are folded into the same latent as NOEC/LOEC** (`ladder_data.py:56-57`), so §1's
  separate "NOEL ≤ LOEL" family does not exist as a family. Defensible, undeclared.

This needs a declared deviation in the addendum and a lead ruling that §1 is satisfied by
construction-via-bounds. It should not be left as an unremarked difference between a stamped
amendment and the code that implements it.

**What *is* right, and I checked it:**

* `tobit_nll` (`ladder.py:141-169`) is a correct censored Gaussian NLL. Exact rows get the Gaussian
  log-density with the `0.5·log 2π` constant; `kind 1` uses `−log Φ(−(lo−µ)/σ)`; `kind 2` uses
  `−log Φ((hi−µ)/σ)`; `kind 3` uses the stable
  `−[log Φ(b) + log1p(−exp(log Φ(a) − log Φ(b)))]` with `clamp(…, max=-1e-7)` guarding the
  degenerate case. `torch.special.log_ndtr` is used throughout, so there is no clamped-survival
  zero-gradient path — the failure mode amendment §1 names. `sigma = softplus(log_sigma) + floor`
  cannot collapse.
* The **duration law** (`ladder.py:112-130`) is right, including the sign. `correction =
  −log(−expm1(−kt))/log 10 = −log10(1 − e^{−kt})` is ≥ 0 and decreasing in `kt`, so
  `theta = theta_inf + correction` is **non-increasing in t**: a longer exposure gives a lower
  effect concentration, i.e. more toxic. It is forced to fp32 inside
  `torch.autocast(enabled=False)`, `t` is clamped at 1e-3 h and `kt` to [1e-7, 60], and
  `reference_fp64` provides the independent fp64 check the amendment requires. Addendum 02 §2
  reports that this test caught a sign error in the first implementation — the fp64-reference
  requirement did its job, and that is worth the lead's notice as a success.
* **EC10 is not fixed relative to LOEC**: `mu = theta + is_ec10 * delta_ec10` with `delta_ec10` a
  free trainable scalar (`ladder.py:206, 232`). Satisfies §1. One inconsistency: `is_ec10` derives
  from `iv.endpoint`, which `build_intervals` populates **only for exact rows**
  (`ladder_data.py:150`), so a censored EC10 row loses its offset in training; `predict_ladder`
  sets `is_ec10` for *every* EC10 row (`ladder.py:417`). A train/predict mismatch on censored EC10
  rows. LOW.
* **Censored-row handling** is correct and refuses to guess: `build_intervals` raises on a censored
  row whose `censor_kind` is not a recognised direction (`ladder_data.py:121-123`). I checked the
  universe: all 14,559 censored rows are `right` (11,280) or `left` (3,279), so **0** would be
  refused. The qualifier semantics are right — "LOEC > x" ⇒ no effect at or below x ⇒ θ > x (lower
  bound); "NOEC < x" ⇒ an effect at or below x ⇒ θ ≤ x (upper bound) — and the qualifier correctly
  overrides the endpoint's default direction (`ladder_data.py:137-147`).
* **A2** (`hinge_loss`, `ladder.py:172-182`) is a correct residual-clipping hinge: zero loss once a
  bound is satisfied, squared residual to the bound otherwise. Two tests assert the gradient
  contrast against A3, which is the point of the ablation.
* **A4** decouples only the acute head and penalises `relu(theta − mu_acute)` with weight 0.1
  (`ladder.py:368-370`), and `ordering_holds` is correctly skipped for it.
* **A0** is `exact_only=True`, which is the published drop-censored status quo. Correct.

### F4 — HIGH. The declared mechanical-parity gate does not exist

`sentinel/models/chemtox/arch_v2_arms.py:209` (`assert_parity`).

Amendment §3: *"Parity is checked in code, not promised. Per fold, the runner logs the row-count
diff and the column-name diff between the candidate's design and each comparator's, and **refuses
to score** if any comparator sees fewer rows, a different target construction or a different row
cap."*

`assert_parity` exists and is correct, and it is called **only** from
`tests/test_chemtox_arch_v2_arms.py:157,166,174,181,189,195`. No production caller exists:
`arch_v2_driver.run_fold:205`, `arch_v3.run_cell:210` and
`scripts/train/chemtox_arch_v2_timing_probe.py:184` merely *record* `H.parity_record(fitted)`, and
`scripts/train/chemtox_arch_v3_mmoe.py` and `scripts/train/chemtox_round3_p1.py` do not even do
that. Every runner scores regardless.

Sub-finding: `scripts/train/chemtox_arch_v3_mmoe.py:140-141` hand-writes the parity record as

```python
"parity": {"n_features": len(fitted.columns),
           "feature_set": "parity block + MoLFormer embedding (same as xgboost_emb)"},
```

— a prose claim with **no `feature_sha256`, no `n_rows`, no `n_pool_rows`, no `aux_rows`**, unlike
every other arm. It should call `H.parity_record`. `scripts/train/chemtox_round3_p1.py` records no
parity record at all.

*Mitigation:* parity is still verifiable post hoc from the registry, and **I verified it for the
live arms.** On T1/G0 the MMoE fits 116,525 rows = 24,079 pool + 92,446 fold-clean auxiliary —
**identical** to `r3_multitask_stack_gbm` under `chemtox_arch_v3_select` — with 1,083 features,
matching `xgboost_emb`'s `85649e17ce…` design exactly in width. R3 receives 1,092: its nine extra
columns are the endpoint indicators, which the MMoE encodes as its two task heads instead (declared
D3 deviation 1). The aux embedding-unmatched counters are identical across the two arms
(2,155/1,971/1,994/1,721 on T1; 402/502/268/392 on T6). **No parity violation found in any
registered row** — but the gate the amendment promises is not there, and the round-3 selection
driver must not ship without it.

*Affected rows:* none need superseding on parity grounds.

### F5 — HIGH. The 192 C2 re-run rows breach P3-1 steps 1 and 3

`sentinel/models/chemtox/arch_v3.py:184-215`; `docs/preregistration/chemtox_round3_addendum_01.md:119-121`.

P3-1 step 1 requires the code-pin entry to be registered **before the first development fit**, and
step 3 requires every development row written before the review passes to carry
`extra.pre_review = true` and the entry's sha256.

Measured from the registry:

| experiment | rows | `pre_review` | `codepin_sha256` | timestamp range |
|---|---|---|---|---|
| `chemtox_arch_v3_select` | 192 | **0 / 192** | **none** | 2026-12-07T21:12:35Z → 2026-12-08T01:07:44Z |
| `chemtox_arch_v3_mmoe` | 21 | 21 / 21 | `af4729ed…` | 2026-12-08T03:38:41Z → … |
| `chemtox_round3_t7/t8_select` | 6 | 6 / 6 | `d3d45593…` | 2026-12-08T03:5x → … |

The code-pin entry was registered at **2026-12-08T03:37:43Z** — between 2.5 and 6.5 hours *after*
every one of the 192 rows. `arch_v3.run_cell` writes no `pre_review` and no `codepin_sha256` in any
of its three registry calls (`arch_v3.py:157-163, 170-176, 184-215`), so a resumed re-run would
reproduce the omission.

Addendum 01 §5 nevertheless lists `chemtox_arch_v3_select` as *"Results already registered under
this entry"*, which is not true of any of them.

*Affected rows:* 192. Their **values are correct** — I re-derived the auxiliary counts behind every
fold and checked the whole `supersedes` chain — so a re-run would buy nothing but two JSON keys.
I recommend the cheaper, more honest route: a **lead erratum** recording that the C2 re-run pre-dates
the code-pin entry and is admitted under P3-1 as a pre-entry development run, plus a correction to
addendum 01 §5, plus the two keys added to `arch_v3.py` for any future cell. If the lead prefers
strict compliance, all 192 must be superseded and re-run.

### F6 — HIGH. Addendum 01 pins the MMoE runner at the wrong hash

`docs/preregistration/chemtox_round3_addendum_01.md:70`.

| source | sha256 of `scripts/train/chemtox_arch_v3_mmoe.py` |
|---|---|
| addendum 01 §3 | `d9c77d169f8727451bd928ad38493bd19bf12447b0d6fafa50666be4bb1b0660` |
| file on disk | `aa7d99eb2fe957bce3ad0ecb95d261d3423949525c32be0c3b5b43c17e028113` |
| registry row `ad6af09e7e45` | `aa7d99eb…` |
| registry row `d92d86e24de6` (addendum 02) | `aa7d99eb…` |

The file's mtime is 22:37, the same minute the entry was registered, so `d9c77d16…` was the
pre-edit hash and the addendum's table was never updated. The addendum is the artefact the lead is
asked to stamp and one of its 23 pins is wrong. The **registry** entry is correct and is what the
21 MMoE rows reference, so no row is mis-attributed; only the document needs correcting, and under
P3-1 step 4 the correction is a new addendum, not an edit.

Related, and confirming that the window is real: `scripts/eval/chemtox_round3_register_codepin.py`
is itself pinned by addendum 01 at `03dccba4…`, and the workstream has since edited it — it now
hashes `941b1a86…`. **Addendum 01's self-pin no longer matches disk and cannot be re-verified**,
because the file is untracked in git and the `03dccba4…` content is unrecoverable. See §3.4 for the
diff.

### F7 — MEDIUM-HIGH. Both code-pin entries are incomplete

P3-1 step 1 defines the entry as *"the file list with sha256 of every round-3 code and data file a
fit uses"*. Neither entry meets that.

**Read as data by round-3 code but absent from the registered `files` map:**

* `docs/preregistration/chemtox_arch_v2_spent_adore_ids_v2.json` — read by `round3._spent_ids`
  (`round3.py:90-92`). In addendum 01 §3's table but **not** in either registry row.
* `docs/preregistration/chemtox_t1_clusters_v2.csv` — read by
  `arch_v3_aux.load_fold_clean_auxiliary` (`arch_v3_aux.py:219`). Same: in §3's table, not in the
  rows.
* `$DATA/processed/chemtox_prospective/prospective.parquet` — read by `round3._spent_ids`
  (`round3.py:87-89`) and by the guard. In neither.
* `$DATA/processed/adore/split_assignments.parquet` — read by the guard's spent-ADORE derivation.
* `configs/chemtox/arch_v2.yaml` — `ARMS.load_config()`, which supplies the caps and the statistics
  block every row records.

**Executed by every registered round-3 row and pinned nowhere at all** — not by either entry, not
by `chemtox_arch_v2_pins.json`, and all four writable (0664):

| module | what it governs |
|---|---|
| `sentinel/models/chemtox/arch_v2_folds.py` | **the fold boundaries** — T1 groups, `T6_FOLDS`, `T6B_GROUP`, `_TOP_BAND`. `arch_v3_aux.fold_exclusion` derives the entire C2 leak cut from these. |
| `sentinel/models/chemtox/arch_v2_harness.py` | `ParityBlock`, `design`, `feature_columns_for`, `fit_entry`, `parity_record` — the parity contract itself |
| `sentinel/models/chemtox/arch_v2_driver.py` | `Context.block`, `Context.aux` |
| `sentinel/models/chemtox/arch_v2_grid.py` | **the hyper-parameter grid** |

GF-2 requires that *"arm set, grid, fold-mean statistic, tie-break and the winner function are
fixed in code and **pinned** below before the first cell"*. The grid module is not pinned.
`arch_v3_aux.py:122-123` discloses the gap for `arch_v2_folds` only. Nothing is contaminated today
— I re-hashed every pin that does exist and all match — but the entry does not do the job P3-1
assigns it, and four writable files silently decide what every round-3 number means.

**Bookkeeping errors in addendum 01 §3:** its file set and the registry row's differ in three
places (the row additionally carries `chemtox_round3_register_codepin.py`,
`chemtox_round3_addendum_01.md` and `chemtox_arch_v2_lead_rulings.md`; the table additionally
carries the two files above). And §3's closing claim — *"All **34** repo files pinned by
`chemtox_arch_v2_pins.json` were re-hashed today and match; **23** are now 0444"* — is wrong on
both numbers: that file pins **28** repo files (all 28 are 0444) plus 7 data entries, 6 non-null.
The verification itself is sound; only the counts are wrong.

### F8 — MEDIUM-HIGH. `--codepin-sha` is accepted unvalidated

`scripts/train/chemtox_arch_v3_mmoe.py:159-174`; `scripts/train/chemtox_round3_p1.py:92, 97-98`.

Both runners require a 64-hex `--codepin-sha` and then stamp it onto every row, but neither checks
that it names a registered `codepin_entry` row, nor that the files it is about to execute appear in
that entry's `files` map with matching hashes. Any 64-character hex string is accepted.

This is not hypothetical. `scripts/train/chemtox_arch_v3_mmoe.py` changed hash in the same minute
the addendum-01 entry was registered (F6), and `ladder.py`, `ladder_data.py`,
`trident2_reimpl.py`, `chemtox_round3_p1.py` and `tests/test_chemtox_ladder.py` were all written at
22:44–22:47, **after** the 22:37 registration — so for fifteen minutes `chemtox_round3_p1.py` would
have accepted addendum 01's sha and stamped every P1 row with an entry that did not contain the
code being run. Addendum 02 (22:52) closed that window correctly, and I confirm all 29 of its pins
match disk. The guard should still exist: have the runner re-hash its own import closure against
the entry and refuse on mismatch.

### F9 — MEDIUM. The development metric scores censored rows as exact points

`scripts/train/chemtox_round3_p1.py:209-222`.

The P1 development folds are drawn inside the training side, which includes the censored rows, and
the score is `S.micro_rmse(pred - y)` with `y = pd.to_numeric(va[LD.TARGET])`. A `>x` row is
therefore scored as though θ = x exactly. Measured on the six live cells' prediction artefacts:

| cell | scored rows | of which censored |
|---|---|---|
| T7/F0 | 50,364 | 3,097 (6.1 %) |
| T7/F1 | 75,467 | 4,103 (5.4 %) |
| T7/F2 | 39,917 | 2,276 (5.7 %) |
| T8/F0 | 51,671 | 4,123 (8.0 %) |
| T8/F1 | 80,817 | 2,541 (3.1 %) |
| T8/F2 | 43,836 | 1,943 (4.4 %) |

Parity holds — every arm is scored identically — but the metric rewards predicting the reported
bound, which is precisely the behaviour P1 claims to improve on, and it is **not the block metric**:
the frozen T7/T8 blocks contain **zero** censored rows, so selection is being driven by a quantity
the test look will not measure. It also makes A0 (which never trains on bound-only rows) scored on
rows of a kind it was built to discard. Fix: score the uncensored subset of each development fold,
or report both, and record the censored fraction of every fold's validation side in the row.

### F10 — MEDIUM. One counted assertion, not four

`sentinel/models/chemtox/round3.py:134-135`.

Amendment §5 and `round3.py:10-16` both promise four subtractions *"each with a counted
assertion"*. The only assertion is

```python
if rep["removed_sealed_arch_v2_blocks"] == 0:
    raise Round3Error("no sealed arch-v2 rows were removed; the id join is degenerate")
```

Nothing asserts the prospective removal (11,437), the ADORE removal, or the T2 class cut, and
nothing asserts that the returned universe is **disjoint** from the three id sets — which is the
property that actually matters and which I had to establish myself (§1.1: it holds). The paths are
hard-coded in `round3._spent_ids:82-93`, and `prospective.parquet` is not in either code-pin entry
(F7), so a moved or truncated file would silently shrink an exclusion and only the sealed check
would notice.

Note also that the realised ADORE counter is **27,624**, not the 28,265 the amendment names: 641 of
the pinned ids are simply absent from `ecotox_aquatic.parquet`. All 28,265 are absent from the
universe, so this is correct — but the counter will not match the amendment's number and a reader
checking `BLOCKS.json` against §5 will think something is wrong.

Minor, same file: `rid = frame["result_id"].astype(str)` at `round3.py:107` and `:115` is dead.

### F11 — MEDIUM. Both code-pin rows are labelled addendum 01

`scripts/eval/chemtox_round3_register_codepin.py:108`.

`model="chemtox_round3_addendum_01"` is hard-coded, so the addendum-02 entry (`d92d86e24de6`,
29 files) is registered as `model = "chemtox_round3_addendum_01"` with only
`extra.addendum = "02"` to distinguish it. The two entries are indistinguishable by `model`, which
is the field a selection or audit query would filter on. It should be
`f"chemtox_round3_addendum_{args.addendum}"`.

### F12 — LOW. `trident2_reimpl` declares an encoder it no longer receives

`sentinel/models/chemtox/trident2_reimpl.py:36-40` and `:11-13`.

The module's declared D3 deviation 1 says its encoder is *"the **frozen** MoLFormer-XL embedding
plus a trainable MLP"*, and its S4 compliance argument rests on that embedding being the
"label-free pretrained component". Addendum 02 §5 S2 then removed the embedding from every round-3
arm (`scripts/train/chemtox_round3_p1.py:122`, `emb_cols: list[str] = []`), so what actually runs
is an MLP on the parity block with **no pretrained component at all**. Addendum 02 §4 describes it
correctly; the pinned module does not. Correct the module's deviation list.

### Observations (no action required)

* **O1. T7 and T8 are not independent.** The natural blocks share **15,877** rows; the primary
  balanced blocks share **32** (32/4,625 and 32/2,450). 334 of T8's 490 species appear in T7's
  natural block, and 428 of T7's 711 units appear in T8's. S3 anticipates this and Holm across
  (2 blocks × candidate arms) is the right conservative treatment; the overlap deserves a sentence
  in the write-up so nobody reads T7 and T8 as two independent confirmations.
* **O2. Amendment §7's T8 composition footnote is not reproducible.** It states 2,265 chemicals /
  3,686 references / training side 167,782 rows; the frozen T8 natural block gives **2,264 /
  3,685 / 167,717**, and the amendment's own pair is internally inconsistent
  (55,567 + 167,782 = 223,349 against a unit-assigned universe of 223,284). T7's figures are exact
  (67,012 + 156,272 = 223,284). I tested four plausible code variants — shared versus re-seeded
  RNG, species sizes computed before versus after unit assignment — and **none** reproduces the
  amendment's numbers, so this is a transcription error, not a superseded draw. Every number in §5
  and in addendum 02 §2 matches the frozen build exactly, so §5's re-issue trigger does not fire;
  a one-line erratum is enough.
* **O3.** §5 states the universe as 223,352 rows; `assign_units` then drops **68** rows whose CAS
  could not be clustered (two unparseable CAS, `10049044` and `16919190`), so the draw universe is
  **223,284**. Disclosed in `BLOCKS.json` as `rows_without_unit`, not in the amendment.
* **O4.** `BLOCKS.json` is 0664 while the four block parquets are 0444:
  `chemtox_round3_build_blocks.py:109-110` chmods only `chemtox_round3_*.parquet`. The record that
  carries the draw's hashes is itself writable. Mitigated, because its own sha256 is in both
  code-pin entries.
* **O5.** `ladder_data.round3_universe` (`ladder_data.py:271-279`) materialises the **targets of
  the T7/T8 block rows** in memory before `training_side` removes them. No block label is read,
  printed or fitted today, and `assert_track_isolation` is correct, but dropping the block ids
  *before* the target join would make it structurally impossible for any code path to hold a block
  label. Recommended, not required.
* **O6. `tests/test_chemtox_arch_v3_foldleak.py` is entirely synthetic.** It never exercises
  `fold_exclusion` or `load_fold_clean_auxiliary` on a real fold, so it would not catch a derived
  unit set that comes back empty on T1 — the exact shape of C2.
  `test_a_fold_exclusion_is_never_empty_by_accident` (`:85-96`) only asserts that an *unknown fold
  name* raises, which is not what its name or docstring claims. One test asserting
  `len(fold_exclusion(pool, "T1", "G0").units) > 0` and that the four T1 counts differ would close
  it.
* **O7.** `scripts/train/chemtox_round3_p1.py:149` contains a dead branch,
  `1 if a == "p1_ladder_A1" and False else …`.
* **O8. P1's current numbers.** The six live `p1_ladder_A3` cells score micro-RMSE **1.91–3.09**
  against `lightgbm_noemb`'s 1.2080 on T1 and the trivial floors. These are early development
  numbers on a different metric and a different universe, and nothing should be read into them —
  but they are far from competitive, and F9 means they are not even measuring the block quantity.
* **O9. The embedding decision (addendum 02 §5 S2) is correct and resolves a real confound.** I
  independently measured the gap it reports: the MoLFormer cache holds **2,010** structures (the
  arch-v2 pool's) against the round-3 universe's **4,146**, so only **72.3 %** of universe rows
  would have had a vector and the rest were zero-imputed. For T7 the held-out units are exactly the
  chemistry least likely to be cached, so coverage would have correlated with the hold-out — a
  confound, not a nuisance. Dropping it for all arms preserves A4 parity. One consequence to note:
  with no arm receiving an embedding, `lightgbm_noemb`'s role as the amendment §3 **"information
  control"** is vacated; the lead should decide whether that label survives.

---

## 3. The scope extension: addendum 02

### 3.1 S3 isolation — verified, and the reported bug is exactly reproducible

This is the most consequential item in the bundle and it is **correct**.

**(a) Against what actually ran.** I read the `result_id`s out of all six completed P1 prediction
artefacts and intersected them with the frozen blocks:

| cell | scored rows | own natural-block ids | own balanced ids | other track's block ids |
|---|---|---|---|---|
| T7 c00/F0 | 50,364 | **0** | **0** | 12,943 |
| T7 c00/F1 | 75,467 | **0** | **0** | 17,369 |
| T7 c00/F2 | 39,917 | **0** | **0** | 9,378 |
| T8 c00/F0 | 51,671 | **0** | **0** | 13,722 |
| T8 c00/F1 | 80,817 | **0** | **0** | 25,239 |
| T8 c00/F2 | 43,836 | **0** | **0** | 12,174 |

**(b) Against a rebuild.** Reconstructing `round3_universe(include_censored=True)` and
`training_side` myself:

* T7: 165,748 training rows — **0** own natural-block ids, **0** own balanced ids, **0** held-out
  units present.
* T8: 176,324 training rows — **0** own natural-block ids, **0** own balanced ids, **0** held-out
  species present.
* Every one of the three development folds per track: **0** block ids on the fit side, **0** on the
  scored side, and **0** fold-key overlap between fit and scored sides.
* T7's training side legitimately contains 39,690 T8-block rows and T8's contains 51,135 T7-block
  rows — **permitted by S3**, and the tracks are separate experiments
  (`chemtox_round3_t7_select` / `chemtox_round3_t8_select`, `chemtox_round3_p1.py:56-57`), one per
  invocation.

**(c) The bug, re-measured.** Under the naive path — `R3.build_universe(include_censored=True)`
followed by `R3.assign_units` — the clustering grows from **2,369** to **2,591** units because the
14,559 censored rows enlarge the chemical set, every unit id is renumbered, and the unit-based
exclusion then removes the wrong units. **Exactly 46,679** T7 block `result_id`s survive it,
reproducing the workstream's figure to the row. T8 is unaffected (**0**), because its key is
species, which is not renumbered — which is itself a useful detail the addendum does not state.
The fix at `ladder_data.round3_universe:236-280` (cluster the uncensored universe, take the
`test_cas → holdout_unit` map, map the censored rows into that space, drop censored chemistry with
no unit) is the right one and reproduces the block build exactly. 1,006 of 14,559 censored rows are
dropped for having no unit; 13,553 are kept. Disclosed in the report dict.

**Where a fitted object could still cross tracks.** I looked for every candidate and found none in
the live code: `H.ParityBlock().fit(tr)` is refit per cell on the fold's own fit rows
(`chemtox_round3_p1.py:177`); `_standardise`, `centre` and `scale` are computed inside `fit_ladder`
on the observations of that fit frame only; the early-stopping split is drawn inside it; one track
per process, with no cross-track cache, no ensemble and no persisted selection outcome. `emb_cols`
is now empty, so the one shared fitted artefact that did exist (the MoLFormer cache — label-free in
any case, and explicitly permitted by S3) is gone. The remaining exposure is procedural, not in
code: nothing yet **prevents** a future driver from reusing "the config chosen for T7" on T8, and
`assert_track_isolation` checks only row membership, never the provenance of a fitted object. The
round-3 selection driver should carry that assertion.

### 3.2 The MMoE stop — sound, and the planned fix is right

I had independently reached the same conclusion before reading addendum 02 §5 S1, from the registry
rather than from the workstream's account:

* `epochs_run` across the 21 registered cells: **60 in 17 of 21**, and 58/55/54/48 in the rest.
  The 60-epoch ceiling binds in 81 % of cells, so the runs were terminated by the budget, not by
  convergence.
* `max_epochs = 60` is a fixed default (`arch_v3_mmoe.py:74`) and is **absent from `_SPACE`**
  (`arch_v3_mmoe.py:88-98`), so no configuration could escape it.
* It is not a compute constraint: `fit_seconds` is 32–34 s, so even a 300-epoch budget is ~3 min a
  cell, trivially inside the ≤ 2 h chunking and the 44 GPU-h cap.
* Amendment §3's M5-X rule — *"no comparator is capped while the candidate trains on everything"* —
  is exactly on point, and F2 of the arch-v2 rulings reads claim condition (a) against whichever of
  `mmoe` and `gpboost_published` scores lower, so a handicapped MMoE would flatter the candidate.

**Stopping the queue was the correct call**, and doing it at 21 rows rather than 192 saved ~6 GPU-h
on numbers already known to be unusable. Keeping the rows and superseding them append-only is right
under P3-1 step 4 and GF-7. A new runner rather than an edit to the pinned `arch_v3_mmoe.py` is
also right: `max_epochs` and `patience` are already fields of `MMoETrainConfig`
(`arch_v3_mmoe.py:74-75`), so the fix needs no change to pinned code.

**Two things the new runner must also fix, or the re-run will be unfair again.**

1. **Early stopping uses a random 90/10 split of the fold's training rows**
   (`arch_v3_mmoe.py:197-202`), i.e. an *interpolation* criterion, while the fold's question is
   unseen chemistry. The registered rows show how far apart the two are: `best_inner_val` is
   0.355–0.460 in standardised units against fold micro-RMSE 1.31–1.83. A unit-grouped inner split
   is the honest analogue. P1 shares the same shape (`ladder.py:351-354`), and there it matters
   more because P1's early stopping *does* fire (`epochs_run` 15–29 of 60).
2. **The acute head trains on heteroscedastic Gaussian NLL** (`arch_v3_mmoe.py:119-124`) while it
   is scored on micro-RMSE and every GBM comparator trains on squared error. This is a disclosed
   D3 deviation ("as L3 reports"), so it may stand — but combined with the epoch cap it compounds,
   and an MSE-head variant reported beside it would cost almost nothing and remove the objection.

The remainder of the MMoE implementation is correct: the scalers and target centring are fit on the
training rows only (`arch_v3_mmoe.py:186-189`), no validation row or scored-fold auxiliary row
enters the fit, the output-space ordering `chronic = acute − softplus(raw)` holds by construction
and is checked (`arch_v3_mmoe.py:243-245`), the NLL omits only an additive constant, `log_sigma` is
clamped to [−6, 4] against collapse, gradients are norm-clipped at 5.0, and every row carries
`extra.pre_review = true` and the code-pin sha256.

*Affected rows:* **21**, all to be superseded with the reason already drafted in addendum 02 §5 S1.

### 3.3 TRIDENT-2 — brief note

Per the coordinator's update, TRIDENT-2 will be **retrained from its Apache-2.0 source** under
addendum 03 and `trident2_reimpl.py` becomes a labelled fallback. That is the right resolution and
it is what S4 requires; I note only the following.

* I verified the clone at `…/scratchpad/trident2_clone/TRIDENT_2` is at HEAD
  **`e5ad83a5fd5a71686dfe83d993924f5e7bba8e2b`** (2026-10-05, "Uploading training data"), working
  tree clean, Apache-2.0 — matching amendment §2 and addendum 02 §4.
* The re-implementation is a **faithful reproduction of the paper's loss and head structure**: four
  heads `NOEC`/`LOEC`/`EC10`/`EC50` (`trident2_reimpl.py:67`), `endpoint_constraint_loss` as a
  `relu` hinge between two point predictions with the source's own defaults — weight 0.1, margin
  1e-3 (`:99, 104-118`) — a taxonomic ranking loss with `lambda_hier` 0.1 (`:100, 120`), an
  `L1Loss`/`MSELoss` point criterion as the source's fallback (`:97, 168`), and `log10(duration)`
  as a plain input feature (`:145`). The D9 code findings quoted in its docstring match the clone.
* It is **not** a faithful reproduction of the *model*. The published method's representational core
  is a fine-tuned ChemBERTa-family SMILES transformer; the stand-in is an MLP on tabular parity
  features and, after addendum 02 §5 S2, with no pretrained component at all (F12). As the
  "strongest published method" of S1/S4 that is **not an acceptable stand-in** — the comparison
  would understate the published method by an unknown margin. As a *labelled fallback* it is
  acceptable **only** under the condition the module and addendum 02 §4 already state: no claim may
  read as "we beat TRIDENT-2", only "re-implemented after Käll et al. 2026, retrained on our
  training side". Retraining from source removes the problem; I endorse that plan.

### 3.4 The register-script edit — benign in substance, but not only the file list

`scripts/eval/chemtox_round3_register_codepin.py`, `03dccba4…` → `941b1a86…`.

I read the file before and after the edit, so I can state the diff exactly. Relative to the version
addendum 01 pinned, the changes are:

1. `CODE` gains a `# addendum 02` comment and five entries — `ladder_data.py`, `ladder.py`,
   `trident2_reimpl.py`, `chemtox_round3_p1.py`, `tests/test_chemtox_ladder.py` (lines 43–48);
2. `GOVERNANCE` gains `docs/preregistration/chemtox_round3_addendum_02.md` (line 52);
3. **also** the `not_pinned_yet` payload list changed (lines 118–120), from
   `["P1 LADDER module + tests", "round-3 selection driver", "ecotox_aquatic_v2 builder +
   sensitivity", "D3 loader", "TRIDENT-2 retrain harness", "CPU published arms", "P2 XSL head"]`
   to `["new MMoE runner with a fair epoch budget", "CPU published arms", "ecotox_aquatic_v2
   builder + sensitivity", "D3 loader", "P2 XSL head"]`.

Everything functional is byte-identical: the hashing routine, the entry-sha computation over
`{addendum, files, n_files}`, the missing-file refusal, and the registry call's shape. **Confirmed
benign** — but it is item 3, not only the file list, so the characterisation "only the list" is not
quite right, and the `not_pinned_yet` change is itself a governance statement. The real cost is the
one noted under F6: addendum 01's self-pin is now stale and unrecoverable, because the file is
untracked in git. The corrected addendum should record `941b1a86…` and note that the `03dccba4…`
content is not retained.

---

## 4. Tests

All run with `CUDA_VISIBLE_DEVICES=""`, `-B`, `-p no:cacheprovider`, `-o addopts=`.

| selection | result |
|---|---|
| `tests/test_chemtox_ladder.py` + `tests/test_chemtox_arch_v3_foldleak.py` | **38 passed** in 2.4 s — matches addendum 02 §7 exactly (31 + 7) |
| `test_chemtox_arch_v3_foldleak`, `test_chemtox_ladder`, `arch_v2_power`, `arch_v2_folds`, `arch_v2_harness`, `arch_v2_mmoe_rx` | **122 passed** in 11.1 s |
| the remaining 16 `tests/test_chemtox*` files | **549 passed, 13 skipped**, 3 warnings, in 253 s |

No failures anywhere in `tests/test_chemtox*`. The gaps are in what the tests *assert*, not in
whether they pass: see **F1** (no test covers A1's target construction), **O6** (the fold-leak
tests are synthetic and one of them does not test what it is named for), and note that **no test
covers the inconsistent-bracket rate of F2** — `tests/test_chemtox_ladder.py` asserts that an
inconsistent bracket is widened and counted, but nothing asserts anything about *how often*, and
nothing asserts that a cell key identifies one latent. A test that fails when the inconsistency
rate on real rows exceeds a declared ceiling would have caught F2 on the first smoke run.

---

## 5. Rows affected, and what must be superseded

| rows | experiment | finding | action |
|---|---|---|---|
| **21** | `chemtox_arch_v3_mmoe` | capped epoch budget (§3.2) | **supersede and re-run** under the new runner. Already the workstream's plan; endorsed. |
| **192** | `chemtox_arch_v3_select` | missing `pre_review` / `codepin_sha256`, registered before the entry (**F5**) | values are correct and re-derived. **Lead erratum + addendum 01 §5 correction + the two keys added to `arch_v3.py`** is sufficient; a re-run buys nothing. Supersede only if the lead wants strict P3-1 compliance. |
| **6** | `chemtox_round3_t7/t8_select` (`p1_ladder_A3`) | **F2** (cell key + merge rule), **F9** (metric scores censored rows as points) | **expect to supersede.** F2 changes the target construction of every observation, so these rows cannot stand once the cell key is re-derived. S3 isolation is verified clean for all six, and the rows correctly carry `pre_review` and the entry sha. |
| **0** | — | **F1** | no A1 row exists yet. Remove `p1_ladder_A1` from the running queue until fixed; supersede any A1 row written before the fix. |
| **0** | — | F3, F4, F6, F7, F8, F10, F11, F12 | no row's value is affected. |

**Nothing may become final** — no final selection, no seeds-for-the-look, no FREEZE, no test look —
until F1, F2 and F3 are resolved and the lead has ruled on them (P3-1 step 5). The frozen T7/T8
blocks, `BLOCKS.json` and the C2 re-run values require no change.

### Status at review close

* The **MMoE supersede has already been executed** while this review was being written: 21
  `chemtox_arch_v3_mmoe` rows with metric `superseded_under_trained` now exist, each carrying
  `supersedes` for the row it retires. §3.2's action is therefore **done**, and correctly, by
  `scripts/eval/chemtox_supersede_mmoe_v1.py` (not pinned by either entry — it should be in the
  next one).
* `p1_ladder_A3` is at 13 of 24 cells on each track and **`p1_ladder_A1` has not started**. The
  arm order in `scripts/train/chemtox_round3_p1.py:52` is A3 → A0 → A1, so **F1 can still be fixed
  before any A1 row is written.** It should be, now: drop `p1_ladder_A1` from `--arms` on the next
  chunk.
* The 6 `p1_ladder_A3` rows I audited in detail have grown to 26. Everything I verified about them —
  S3 isolation, `pre_review`, the code-pin sha, the interval counters — holds for the whole
  experiment by construction, but F2 bears on all 26 equally.
