# M6 SENTINEL-Hydro, round 4: closing record (2026-12-15)

**Written** 2026-12-15, 00:45 EST onward, by the M6 workstream agent (AI-assisted). It is written at the lead's
instruction to close round 4 under option (c).

**Basis:**
- the stamped amendment `hydromet_round4_amendment.md` (sha256 `5e49a4c6…b7f`, stamp row `ec89ffbcf235`);
- lead rulings 01 (`f6183235f81a`) and 02 (`dfe1a5570373`);
- the S4 release (`3b4264a9249d`).

The full run history is in `docs/plans/round4/M6_round4_dev_log.md` (R4-D1 to R4-D17).

## 1. Outcome: G-S STOP. Round 4 has no claim model

Gate G-S ran once, at 00:38–00:45 EST:
- script `scripts/eval/hydromet_r4_gate_s.py`, under code-pin v10 (row `621824e0451e`), rc 0;
- record `$RUNS/hydromet/round4/gates/gate_s.json`, sha256 `7974ad9df4fac8632a4f10078f6dc95af42ee05322958b672271c0a2f4a95035`;
- decision row **`3aba5953df3f`**, `gs_pass = 0`.
- The G-S cells **equal** the K2 cells (3,018,757 `temp_c_mean` / 3,123,883 `temp_c_7dadm`). The governing bar
  0.0989422 is the stamped 0.09894224.

**Pooled LORO-dev J_T, seed 0, K2 cells** (rows `M6R4/gate_s`):

| Model | Row | J_T | `temp_c_mean` | `temp_c_7dadm` |
|---|---|---|---|---|
| X-EW (G1c + Pc-Q, equal weight) | `5d40cf138fe5` | **0.100961** | 0.09409 | 0.10783 |
| X-STACK (cross-fitted) | `a0033b523a10` | 0.101995 | 0.09362 | 0.11037 |
| **R4-A nested** (A1 chosen in all six folds) | `7fc4f72e10f4` | **0.102738** | 0.09673 | 0.10875 |
| A1 (donor series as features) | `a12f2ddeb06f` | 0.102738 | 0.09673 | 0.10875 |
| X-KNN (donor observed climatology) | `89e24968bd4a` | 0.102823 | 0.09575 | 0.10990 |
| G1c | `9bb8a2f8de41` | 0.103196 | 0.09588 | 0.11051 |
| G1c-Ta | `d00be66cb655` | 0.105576 | | |
| G2c | `28ec67133711` | 0.108030 | | |
| A2 (residual form) | `8d0c2b9599d7` | 0.110619 | 0.10605 | 0.11519 |
| Pc-Q | `690073d25c10` | 0.113114 | 0.10657 | 0.11966 |
| Pc | `1c15d507d34b` | 0.113929 | | |

**The criteria (amendment §5):**

| Criterion | Outcome |
|---|---|
| (i) J_T^nest ≤ 0.098942 | **false** (0.102738) |
| (ii) both endpoints below G1c and below X-EW | **false** |
| (iii) better than G1c on ≥ 4 of 6 folds | **false**: R2 and R6 only |
| (iv) below X-KNN | true, by 0.08 % |

**Consequences, as stamped:**
- R4-A stops and is reported.
- **Stage K is not run:** no seeds 1–2, no matched-seed G-family or R-TDc fits, and no R-SDc (its approval of about
  50 GPU-h was conditional on G-S).
- **U-1 is not scored.** Its keys-only lock stays (row `f2195f5a0fc6`, `label_values_read: false`).
- **The England T-E block stays UNSEEN.**
- No further GPU work.

## 2. The rows behind the gate

| Item | Rows and records |
|---|---|
| Diagnosis | 89 rows `M6R4/diag_k2`, record sha256 `1884350b…031a`. It reproduces all nine K2 J_T values to 1e-9. Seed-0 X-EW source: `5f526a3f68f5` |
| S2 | X-STACK `09cfbfa34ba5`; G1c nested selection `5702be851bf9`. δ_G1c = 2.8e-17, so m = 0.02 |
| S3, L-4 equivalence | `0f9c52234124` and `5d41e3e02c8e`, max \|Δ\| = 0.0 °C in every fold. Record sha256 `35947deb…233f` |
| X-ABL reproduction | `297f3ed84691`, superseding the defective `595e8b45e3f7` |
| U-1 lock | `f2195f5a0fc6` |
| Code pins v1–v10 | `9d7a1c5334f5`, `e150551dea07`, `b9cdfd85dcfd`, `5d358a8b9be9`, `7384c234bb57`, `6f8beaacabe8`, `11ddf68f2184`, `d874fe7e6bf4`, `54a231e2c357`, `621824e0451e` |

## 3. Reading (development evidence on a re-used cell; it estimates no generalisation)

1. **Donor physics adds a little on 7-DADMax and nothing on the daily mean.**
   - A1 against G1c: 7-DADMax 0.10875 against 0.11051 (−1.6 %); daily mean 0.09673 against 0.09588 (+0.9 %).
   - Pooled, the gain is 0.45 %, against the 2 % margin.
2. **The parameter-free X-EW beats every learned fusion tried:**
   - feature-level fusion (A1, 0.102738);
   - residual fusion (A2, 0.110619);
   - the cross-fitted convex stack (X-STACK, 0.101995).

   In leave-region-out transfer, a fixed equal average of the tuned GBM and the flow-scaled donor air2stream is the
   strongest model on this cell. It is an ensemble of two existing baselines, not a new method.
3. **The attribution to physics is not shown.** A1 beats the no-physics donor-climatology control X-KNN by only 0.08 %.
4. **Consistent with the diagnosis.** About 80 % of the error is site-level (offset and seasonal cycle), and the
   day-to-day error is shared across model families. Neither a learned map from statics (round 3, C1-B) nor a donor
   series used as a GBM input (round 4, A1) closes the site-level gap better than averaging the two families.

Rounds 3 and 4 agree on the reading: on US LORO-dev, tuned GBMs and donor-regionalised air2stream are the bar, and no
physics hybrid has beaten their simple average.

## 4. Incidents

| Entry | Incident | Status |
|---|---|---|
| R4-D5 | S2 `--register` and the S3 queue were started at load1 89, above the 80 stop rule. Both were killed by PID within about 15 s, while still loading data. Nothing was written: no record, no row, no GPU. | Replaced by a load-gated lane runner. v2 and v3 of the runner log the load value each decision used |
| R4-D13 | The X-ABL check showed the round-4 GBM path reproduces G1c's `temp_c_mean` bit-for-bit, but `temp_c_7dadm` only to max \|Δ\| 0.0949 °C (RMS 0.0046 °C; 0.98 % of cells). The probable cause is LightGBM multithreaded non-determinism with weighted grab rows. | Lead: no rule change; disclosed in the G-S record; frozen recipes not switched to deterministic mode |
| R4-D13 | Registration defect: row `595e8b45e3f7` held inf, because `max(x or inf)` turned an exact 0.0 into inf. | Fixed under pin v9 and superseded by `297f3ed84691` |
| R4-D16, R4-D17 | Rebalancing. A fourth S4 lane was added within A8. Lane e's runner was stopped so another lane could take a2 R4 without a collision; its running job, a2 R1, finished as an orphan and was watched by hand. | All 18 fits completed |
| R4-D17 | Monitor watches were armed with 30-minute timeouts, against the lead's 10-minute limit. | Corrected: waits ≤ 3 min in the foreground, otherwise in the background |
| R4-D8 | One time stamp in a draft amendment header ("about 20:40 EST") was later than the `date` output. | Corrected before sending, and the sha re-stated |

## 5. Lessons for any later Hydro round

1. **Beat the parameter-free ensemble, not only the strongest single baseline.** X-EW was the decisive bar.
   Round 3's K2 lacked it; round 4 added it at review (C-1) and it decided the outcome.
2. **Information, not capacity.** The site-level share of the error (offset plus seasonal cycle, about 80 %) is the
   target. A next lever should bring genuinely new site information to every model under parity, for example more
   training sites or new site attributes such as baseflow index, upstream storage and shading. More model structure is
   not the lever.
3. **Pin and test equivalence first.**
   - The bit-identical L-4 check is what made the donor series trustworthy.
   - The X-ABL check exposed non-deterministic refits before they could silently move a gate.
4. **Process.**
   - Launch only through the load gate.
   - Never use a truthiness test on a numeric value that is written to the registry.
   - Keep every wait within the stated limits.
   - Give each fold to exactly one lane, so lanes cannot collide.
