# M4 SENTINEL-Toxin — deviation and citation corrections, 2026-12-07

A record, not a protocol: nothing here changes a rule. Written under
`docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md` (D6, A6). Governing texts in precedence order:
the round-3 rulings, `chemtox_arch_v2_lead_rulings.md` (`553be413…`), the stamped arch-v2 amendment.

Earlier files are **not edited**. `docs/plans/round3/M4_round3_plan.md` is left byte-identical at
sha256 `2a718a06…266c`, the value the round-3 amendment pins, so the document the lead ruled on
stays as it was. The corrections below govern wherever that plan differs.

---

## 1. Deviation D-C2: the arch-v2 auxiliary rows leaked each validation fold's chemistry

**Recorded before any round-3 stamp, as the review requires.**

**What happened.** `sentinel/models/chemtox/arch_v2.py::auxiliary_rows` builds its hold-out set from
the **sealed test blocks only** and takes **no fold argument**:

```python
held_units = set(split.loc[split["block"].isin(("T1_test", "T6b_test")), "holdout_unit"].astype(int))
```

`arch_v2_driver.Context.aux` therefore cached on `(target, track)` and reused one auxiliary set for
every selection fold, and `arch_v2_harness.fit_entry` concatenated it into
`r3_multitask_stack_gbm`'s design matrix. The pool-validation folds hold out **train_pool** units,
which are not in `held_units`, so each fold's held-out chemistry was present in the auxiliary rows
of the model being scored on it.

**Scope.** 192 cells of `chemtox_arch_v2_select`: T1 (32 configurations × 4 folds) and `G2xTOP`
(16). They are **inadmissible for selection**. R2 is **not** affected: `needs_aux` returns `"H2"`
for it and the guarded H2 reader returns no `censor_kind`, so the driver handed it `None` — its rows
record exactly that, and it received no censored rows at all.

**Evidence from the registry alone.** All 32 cells of each T1 fold carry a byte-identical
`extra.aux_leak_counters` signature (`admissible_rows` 121,678 on T1, 45,661 on T6), and likewise on
T6. Folds that hold out different chemistry cannot leave identical counts.

**Fix.** A new module, `sentinel/models/chemtox/arch_v3_aux.py`. **Nothing pinned is edited:** it
calls the pinned `arch_v2_guard.load_auxiliary_rows`, so all seven stamped exclusions and the
guard's own re-checks still apply, and then subtracts, per fold:

1. every row whose chemistry sits in a unit the fold **genuinely** holds out, derived as
   `validation units − training units`;
2. every row sharing a `(test_cas, latin_name, duration_h)` cell with a validation row;
3. every row inside the fold's **validation duration band**, where the fold declares one.

**A sub-decision worth recording, because the first implementation was wrong.** Applying the unit
cut blanketly to T6's S1/S2/S3 removed 89–98 % of the auxiliary rows (45,661 → 980 on S3). Those
folds hold out a *duration band* with the chemistry deliberately **seen** — the pool's own training
rows contain those chemicals — so cutting their chemistry removes no leak and simply starves the
arm, making the re-run a different, handicapped model instead of the same model on clean data. The
unit cut is therefore **derived, not asserted**, and rule 3 does the work on a duration fold. Caught
by smoke-testing the loader on real folds before launching; the over-cut never reached a registry
row.

**Measured effect of the fix** (counts only, no label read):

| fold | track-level aux rows | fold-clean | removed: unit / cell / band |
|---|---|---|---|
| T1 G0 | 121,678 | 92,446 | 29,232 / 0 / 0 |
| T1 G1 | 121,678 | 86,277 | 35,401 / 0 / 0 |
| T1 G2 | 121,678 | 95,528 | 26,150 / 0 / 0 |
| T1 G3 | 121,678 | 91,778 | 29,900 / 0 / 0 |
| T6 S1 | 45,661 | 27,838 | 1,000 / 6,314 / 10,509 |
| T6 S2 | 45,661 | 36,134 | 182 / 2,441 / 6,904 |
| T6 S3 | 45,661 | 19,066 | 1,520 / 8,873 / 16,202 |
| T6 G2xTOP | 45,661 | 23,240 | 8,477 / 0 / 13,944 |

The T1 cut of 24.0–29.1 % of auxiliary rows independently reproduces the review's measured
24.2 / 29.0 / 21.3 / 24.5 % coverage.

**The tests that would have caught it.** `tests/test_chemtox_arch_v3_foldleak.py`, 7 tests on
synthetic frames: validation-fold chemistry removed; a validation cell removed even when its unit is
retained; the T6 band removed; the filter **fails closed** when an excluded row survives; a
degenerate CAS map cuts nothing and the post-filter assertion is what catches it; **identical
counters across folds are refused** (`counters_differ_across_folds`, the one-line guard that would
have failed on cell 2 of the v2 queue); and an unknown fold name raises. The v2 suite's
`test_r3_stacks_chronic_rows_with_an_endpoint_indicator` asserts that stacking *happened* and never
that it was *admissible* — that was the gap.

**Re-run.** Experiment `chemtox_arch_v3_select`, 192 cells, each row carrying `supersedes` for the
v2 cell it replaces, the per-fold counters, and the registered directional prediction. Append-only:
the 1,384 v2 rows stay.

---

## 2. Citation correction under A6 — the duration-law kill rests on our own evidence only

The lead's A6 check established that Zenodo deposit **20470879** was deposited by Xu Wenhao (BUPT)
and links no paper, so the citation "Huang, Zheng, Zheng, Xu 2026, *Molecules* 31(13):2203,
DOI 10.3390/molecules31132203" is **unverified and supports nothing**.

`docs/plans/round3/M4_round3_plan.md` cites it in §4.1, §4.2, §4.4(3), §5(3) and in the kill table,
including a reported significance value. **Every one of those citations is withdrawn.** It is not
used in the round-3 amendment, which states so in §3, and the deposit is not downloaded.

**The kills stand on our own measurements, which is how the lead re-grounded them:**

- `ted` and `timehead`: `r1_monotone_gbm` is the **best arm on T6** at pool validation, inside a
  total arm spread of 0.012 across six arms, and `T6a_test`/`T6b_test` are **descriptive only** under
  F1. A duration-shape claim has less headroom than the measurement error, on blocks that cannot
  carry a label.
- `rx_chemprop` and the embedding lever: the MoLFormer-XL block is **worse** than no embedding on
  T1 pool validation (`rx_lightgbm`, `xgboost_emb`, `rf_emb`, `rx_catboost` all behind
  `lightgbm_noemb`), with 2,010 structures embedded and 0 unmatched rows, so it is not a build
  failure.
- The DEBtox baseline dies with its track, which was T6a.

Two external corroborations in the plan are **retained** because they were opened: Yuan et al. 2026
(a 3D model only matches GPBoost) and Viljanen 2023 (factorisation matches well-tuned ML). The
plan's §4.4(3) sentence "three independent confirmations" and §4.3(c)'s "four independent readings,
four ties" are each reduced by one: **three ties, from Yuan 2026, Viljanen 2023 and our own
embedding negative.**

Also withdrawn with it: the plan's §7 "hypothesis I decline to build on" paragraph, which was
anchored on that deposit's residuals. The underlying question — whether discarding `>` rows biases
long-duration predictions, and in which direction — is still open and is tested inside the
amendment's A0-vs-A3 ablation, where it belongs.

---

## 3. TRIDENT-2, D9: settled from code, recorded here for provenance

`github.com/StyrbjornKall/TRIDENT_2`, Apache-2.0, cloned to the session scratchpad (not vendored,
nothing executed), git HEAD **`e5ad83a5fd5a71686dfe83d993924f5e7bba8e2b`** (2026-10-05).

- The regression criterion is `nn.MSELoss()` or `nn.L1Loss()` (`training/train_utils.py:742-748`).
- `endpoint_constraint_loss` (`model/model_utils.py:58-81`) is a `F.relu(lower + margin - higher)`
  hinge **between two point predictions**.
- `grep -ni` for `censor|tobit|interval_|survival|log_ndtr|lt_mask|gt_mask|bounded` over `src/`,
  `scripts/` and `preprocess_tox_data/` returns **zero** matches. A `conc_sign` column (`=`, `>`,
  `<`) survives preprocessing and is filterable, but whatever passes is scored on its point value.

**Per D9: points plus an ordering penalty, so P1's novelty claim stands, scoped to "interval
likelihood with ordering by construction".** TRIDENT-2's reported numbers remain **[UNVERIFIED]**:
bioRxiv `10.64898/2026.09.23.753795` returned 503 to every automated fetch. No statement in the
round-3 amendment depends on them.
