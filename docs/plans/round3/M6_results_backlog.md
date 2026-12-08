# M6 SENTINEL-Hydro: RESULTS.md backlog (lead ruling A9)

**Drafted** 2026-12-07 by the M6 workstream agent (AI-assisted), for the lead to merge.

**Rules for these drafts:**
- Registry ids only. No new number is introduced.
- Every value quoted is either a registered row value or a figure already stated in a stamped lead file, which is named beside it.
- Negatives are reported as plainly as positives.

**Coverage.** These entries cover what review W1 found missing for M6, plus what round 3 has produced so far.

---

## Drafts, newest first

- **2026-12-07: M6 track R, leave-region-out CV cell scored once (`M6R/cv_v1`, 790 rows; frozen scorer `scripts/eval/hydromet_score.py` through `scripts/eval/hydromet_r3_trackr_cv.py`; round-3 lead rulings §B M6; descriptive, no claim).**
  - **Setup** (protocol §10, as frozen): six HUC2 macro-regions; family `ealstm` and `ealstm_gbmblend`; comparators fixed in `hydromet_track_r_comparators.json`; Holm over 8.
  - **Result: 0 Holm rejections, 0 won.**
  - **Temperature, EA-LSTM against the GBM: the EA-LSTM is behind.** Median-site KGE difference:
    - temperature mean −0.0204 [−0.0370, −0.0050] (`7cfb2829ace2`);
    - 7-DADMax −0.0215 [−0.0427, −0.0054] (`1e797ff6ce72`).
  - **EA-LSTM against regional air2stream:** −0.0079 [−0.0244, 0.0042] (`1b1d1cdea6e3`) and −0.0148 [−0.0401, 0.0013] (`19fb071a4d9e`).
  - **Blend:** level with the GBM on temperature, +0.0037 (`c7dc90c339f9`) and +0.0015 (`cb8a9b09246e`). Ahead on DO mean, +0.0264 [0.0100, 0.0546] (`c42d2871c38b`), not Holm-significant.
  - **DO, EA-LSTM:** +0.0350 [−0.0030, 0.0627] against the GBM (`037ecc77d4ee`) and +0.0424 [0.0026, 0.0819] against physics (`05add83972f0`).
  - **Caveat.** The CV cell includes the US validation cell, which was used in six selection cycles. These numbers are development evidence only. They do not repeat the test-block comparison.
  - **Reading.** Under regional transfer the EA-LSTM falls further behind the GBM on temperature, and its edge over physics (seen on `M6/test`) disappears.
- **2026-12-07: B-2 closure, default-path byte-identity check (`hydromet_round3/b2_identity`, row `ab31e9602941`).**
  - **Compared:** `QStack.fit_oof` of `gbm.py` `e97af854` (git `9b4293e`) against `be352230`, with both `stop_on="inner"` and the default.
  - **Result:** byte-identical Q̂, booster text and shared info fields in all 16 synthetic-fixture cases. No observation was read.
  - The `fit_holdout` switch was confirmed live. The lead re-pins `B2_HASHES`.
- **2026-12-07: residual diagnostic RETRACTED** (round-3 lead rulings §B M6; `docs/preregistration/hydromet_sota_residual_diagnostic_retraction_20261207.md`).
  - **Why:** two of its three model families were scored partly in-sample (the GBM refits and the inner-donor physics), so its S, K and R²_cv statistics and its "indeterminate" or "not computable" verdicts are void.
  - **Effect:** the claim of a shared, input-limited error is unsupported; it is neither shown nor refuted.
  - It never had a registry row.
- **2026-11-14 to 2026-12-07: discharge as input, step 1 (`M6SOTA/discharge_input_v1`).**
  - **Records:** entry stamped (row `e5204edddc21`); stop rule before the first fit (row `a0ca527d75a7`).
  - **The leak was closed:** the stopping set of the discharge GBM was moved from inner rows to held-out fit groups (`gbm.py` `be352230`).
  - **Two Q̂ seeds are VOID:** seeds 0 and 1 of 2026-11-14 came from an unsaved intermediate code state (round-3 lead rulings §B M6). They were moved aside and regenerated on 2026-12-07 under `be352230`. The seed-0 members built on them were recalibrated with the other seeds.
  - **Outcome (2026-12-07): the bar is NOT met; the discharge-input lever closes.**
    - The chain finished at 18:20 EST: Q̂ seeds 0 and 1 regenerated, then construction-b members for seeds 0, 1 and 2 (`round3/logs/dq_chain.log`).
    - **The bar-facing number is the lead's.** The lead ran `scripts/eval/sota_hydromet_dq_jsonde.py --register`, the code that produced G1's figure (stop rule "computed_by"). Its reproduction checks agree (G1 0.108000, P 0.145442).
      - Flow-scaled claim-form J_sonde, 3-seed mean: **0.14028** (`bd7d23e4ee3b`), against the bar of **0.10958**.
      - Per seed: 0.14123 (`7182f0223c9a`), 0.14088 (`773c0019fcf4`), 0.13873 (`406f855c2dd3`).
      - Unscaled: 0.13840 (`25ad6ecf9b6c`).
    - **M6's own parallel metric (NOT THE BAR):** flow-scaled minus unscaled, as a standardised MSE in observation-SD units. Its 3-seed mean is +0.00209 (`1f294ad7c811`; per seed `2f1182389458`, `6bfdc29b2165`, `b25ee75f962c`). The sign agrees: scaling by discharge did not help.
    - **Wording:** "Adding forcing-only discharge (Q̂) to the temperature model did not reach the pre-registered bar on the inner development cell; the lever closes." The inner split is a development cell, so this estimates no generalisation.
  - **Step 2 (oracle):** dropped.
- **2026-11-13: SENTINEL-Hydro D2 ThermOx-T stopped at three fits; the round's answer is negative** (entry 5 stamped, row `0aa6126335be`; rulings `d289bccd…`).
  - **Stop rule:** written before the first fit (mtime 14:39:32, first fit 14:39:45). The bar was 0.11890: D1's grid-to-claim ratio plus one pooled seed SD.
  - **Seed-0 J_sonde of the three grid points:**
    - g1 0.12029 (`6ddedc11a6b0`);
    - g2 0.13976 (`0d9c932025e3`);
    - g3 0.12439 (`77965b10bf2b`).
  - **Outcome:** J selected g3 (`1571ad368d84`), so **STOP** (`1458e5a6dc86`). Even the grid's best point is above the bar. Cost about 0.8 GPU-h.
  - **No arch-v2 arm adds skill over a stack of the references on the inner rows.** As stated in entry 5:
    - references-only stack 0.11129 (`24a55049beb1`);
    - references-only stack with R-TD-W 0.10996 (`fae3f4e8ac3d`);
    - D3 0.11186 (`c575aa8884f7`).
  - No validation-cell scoring of the round was opened.
- **2026-11-11/12: SENTINEL-Hydro D1 GSO-MT complete; gate G-D1a FAILED** (14 runs; selection g1, row `ac5c0fb24f78`; gate row `29ec9b38f6f1`, value 0.0205 against the threshold 0.03).
  - **Consequence:** every model's claim configuration became its no-grab variant.
  - **D1 claim form** (`abl_nograb`, seeds `49b05d152e26` / `678c91355a39` / `c14fdc185ef3`; 3-seed mean 0.11998 as stated in entry 5): behind G2 no-grab (`d83d210491fb` / `1bed75762bba` / `de1d08a4a7f5`).
  - **Diel heads against independent heads** (ablation b; `0e9335826401` / `4164d6c7272b` / `e6cd443c8d83`, the last superseding `ddfba2a8fa81`): no material gain.
  - **References** (`M6V2/inner_v1`, 117 rows):
    - G1 grab form (`bb41e4263398` / `e370326c424b` / `5f702b67b37e`) is the strongest single model; it sets the 0.10958 bar (discharge-entry rulings §2).
    - R-TD in both forms (`be0e607f348a` …; `74950e050220` …).
    - P (`bf99badf22c4`).
  - **Reading (information against capacity):**
    - grab samples improved the GBMs' J_sonde far more than the neural models'. Compare G1 / G2 grab rows with their no-grab rows (`20bc669aa633` …, `d83d210491fb` …) and with D1 (`29ec9b38f6f1`);
    - capacity did not help (R-TD-W `e6a05b50d0cb` …);
    - **all numbers are on the inner development cell, which estimates no generalisation.**
- **2026-11-11 to 2026-11-14: records stamped without a RESULTS line:**
  - arch-v2 stamp and release rows `b37a0319964c`, `e956ed69fd42`, `12419170b007` (entry 2), `c0cc484556f4` (entry 3), `2db7ae265b5f` (entry 4) and `0aa6126335be` (entry 5);
  - code pins `7744d6502add`; pins `4a3779d5f227`;
  - lead CPU ruling `a15c846c1d5f`; batch confirmation `68544edc55b5`; entry-2 rulings `129fa226305d`;
  - joint-validation ruling `1d0ecb11990f` (not released);
  - EA rulings 01 `c54aa0c085a0`;
  - EA protocol v1.2 snapshot `ffb8bfe2c117` (**not binding**: v1.1 `317ca4e0…` binds, lead 2026-12-07);
  - EA split preview verification `06e7ea1cb769`;
  - lead design rows `ea6f8bfa0788` / `5281441b0a04`.

---

## Items the merge must not do

- **The lever reference seeds** (`ealstm_ws` inner MSE, quoted in RESULTS 2026-11-10) have no registry row (review W3). They are not re-quoted here. They need an append-only registration from their artefacts first.
- **`M6N/inregion_val_v1`** carries `holm_reject: true` on six rows (for example `8287c1ca4e3b`) and `won: true` on a descriptive validation cell (`958f0c24cf81`). These are two-sided, not sign-enforced (review W8). Merge them only with that caveat, or after append-only correction rows.
- **Not a result:** `docs/preregistration/hydromet_round3_amendment.md`, drafted 2026-12-07. It is awaiting the lead's stamp.
