# SENTINEL-Lite (M7) — architecture round v2: reporting note of 2026-11-12 (entry 16)

**Written by:** M7 (SENTINEL-Lite workstream), 2026-11-12, 03:50 EST, at the lead's direction (message of
03:43 EST). Dated, numbered, append-only; a **new** file.

Numbering continues `docs/preregistration/lite_arch_v2_deviations_20261112.md` (entries 12 to 15, sha256
`8570f12f725e353d97d395c4ac7c831a2b1d37677c3cc745a03240967b52659e`, 0444), which is **not edited**. The stamped
deviations file (`23e6fd87…642c`) keeps its bytes. Binding rulings: `lite_arch_v2_lead_rulings.md`
(`95d5bdcb…d9c29`) and `lite_arch_v2_lead_rulings_02.md` (`c95bffe0…eb14`, registry row `9a52a3b70870`); stamp row
`5879088974eb`.

---

## Entry 16 — why the 3e-4 DenseNet arms score like ordinary comparators, and what every table must carry

### What happened when the arms were re-scored in fp32

Under ruling L-1 all four DenseNet comparator arms were re-scored in fp32 from their saved checkpoints on
2026-11-12 (03:33–03:37 EST, four jobs, all exit 0, 0.0660 GPU-h in all). The two 3e-4 arms **did** produce a
complete set of finite metrics, so the conditional clause of entry 13 — "where the frozen scorer returns a
non-finite primary metric" — **never triggered and no `mdsa_not_finite` row was written**. Entry 13 is accurate as
written; the fact that its condition did not arise is part of this record.

| Arm, `national_val` fp32 | Secchi MdSA | Turbidity MdSA | TSS MdSA | chl-a bal-acc | `val_p2` FNU MdSA |
|---|---|---|---|---|---|
| `P3a_densenet_lr1e-4` (stable) | 42.889 | 105.483 | 95.648 | 0.346 | 196.337 |
| `P3a_densenet_lr3e-4` | 49.067 | 87.451 | 82.203 | 0.345 | 183.479 |
| `P3b_densenet_parity_lr1e-4` (stable) | 36.092 | 87.880 | 78.064 | 0.414 | 195.470 |
| `P3b_densenet_parity_lr3e-4` | 37.824 | 92.640 | 86.818 | 0.446 | 199.233 |

Read alone, the 3e-4 rows look like ordinary comparators — in places better than the stable 1e-4 arms. **They are
not.** Two things hold them up.

1. **MdSA is a median.** On `national_val` the 3e-4 ensembles put 37 (P3a) and 40 (P3b) of 2,020 chips above 10⁴
   units, with maximum log10 predictions of 492.3 and 171.3 and 2 and 0 chips past the range of the `10**x`
   back-transform, over 31 and 33 water bodies. A median statistic absorbs that; the mean-based secondaries would
   not, had the affected rows entered them.
2. **Most of those predictions are on chips with no label for the target, so they never enter a metric at all.**
   The scorer's own finite-label mask drops them. Counted per target on the fp32 ensemble predictions:

| Arm | Target | Chips predicted above 10⁴ units | of those, **labelled** (enter the metric) | max abs log10 prediction |
|---|---|---|---|---|
| `P3a_densenet_lr3e-4` | Secchi | 9 | **8** | 25.6 |
| | Turbidity | 20 | **0** | 120 |
| | TSS | 23 | **0** | 207 |
| | chl-a | 23 | **8** | 207 |
| | *total entering a primary metric* | | **16** | |
| `P3b_densenet_parity_lr3e-4` | Secchi | 25 | **23** | 48.7 |
| | Turbidity | 30 | **5** | 71.6 |
| | TSS | 35 | **3** | 92.2 |
| | chl-a | 38 | **9** | 159 |
| | *total entering a primary metric* | | **40** | |

(The per-target counts sum differently from the 37 and 40 above: those are chips with any of the six target heads
absurd, FNU and SSC included.)

So the ordinary-looking MdSA of these two arms **is partly an accident of which chips carry labels**. Had the
labelled subset fallen differently, the same models would have scored far worse on the same protocol, with nothing
else changed.

### The rule

- **Every table that quotes a 3e-4 MdSA carries the instability counts beside it** — chips above 10⁴ units, chips
  past the back-transform, maximum log10 prediction, water bodies affected — and states that most of the absurd
  predictions fall on chips without a label for that target and so never enter the metric. A 3e-4 number is never
  reported bare.
- The counts are in each row's `extra.instability` (ensemble and per seed) and in the run directories'
  `summary_fp32.json`, so no table has to recompute them.
- The instability is a property of **the published recipe at that learning rate in our hands**, never of DenseNet
  (ruling L-2): the 1e-4 configuration is stable, and it is the configuration the pre-registered tie rule of DS-11
  keeps.
- `val_p2` is clean for all four arms at both learning rates and both precisions (maximum log10 prediction 2.18 to
  2.80, no chip above 10⁴ units), and every table that reports the national instability says so — that is the block
  where Q7 requires both rates.
- Nothing here changes a threshold, a metric definition, a gate or a comparator's predictions. No clipping, no
  winsorising, no exclusion: the rows stand as the models produced them, and the counts are how a reader sees what
  the median hides.

### Provenance of the numbers

Computed from the fp32 ensemble prediction tables written by the re-score,
`$SENTINEL_RUNS/lite/litev2_P3{a,b}_densenet*_lr3e-4/pred_national_val_*_fp32.parquet`, by counting
`|log10 prediction| > 4` per target and intersecting with a finite label for the same target. The diagnosis that
separated our fp16 evaluation defect from this instability is
`$SENTINEL_RUNS/lite/logs_arch_v2/diag_p3_nonfinite_20261112-030302.log`, logged in the GPU ledger as a diagnosis
of 0.0205 GPU-h under ruling L-4.
