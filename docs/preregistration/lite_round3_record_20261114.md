# SENTINEL-Lite — entry 22: round 3's arm, and a measurement-validity finding about the selection unit

**Written by:** M7, 2026-11-14, **02:20 EST** (`date` read immediately before writing: Sat 14 Nov 2026 02:18 EST),
to the lead's ruling of 02:16 EST. Dated, numbered, append-only; a **new** file. Entries 16–21 are not edited and
keep their bytes; **entry 21 (`lite_round3_prereg_20261113.md`, prereg row `250e45e7dbb0`) keeps its bytes** and
stands as the record of what round 3 set out to do.

---

## 22.1 What round 3 ran, and what it scored

`context_free` — ANCHOR-Lite with the context removed from the FiLM and the heads, KD weight 0, everything else
unchanged — three seeds and one evaluation, code-state row `1d18b529baad`, all four jobs exit 0.

| Target | Value | n | row id |
|---|---|---|---|
| Secchi MdSA | 35.2285 (CI 30.63–39.61) | 1310 | `98d9b92e7cb4` |
| **turbidity MdSA** | **79.7730** | 597 | `5886c189d3ef` |
| TSS MdSA | 94.6302 | 451 | `a588aeb71ddb` |
| chl-a bal-acc | 0.4150 | 495 | `4c48ea9061e3` |
| `val_p2` FNU MdSA | 150.7204 | 153 | `0afc75d1222d` |
| `turb_fnu` **[descriptive, n=15]** | 323.0595 | 15 | `1d6e191faeb6` |
| `ssc` **[descriptive, n=41]** | 333.1084 | 41 | `1541294dba15` |

**It fails the H1 Secchi fence**, which is the fence that governs. **It also has the best turbidity of any arm or
comparator in either round** — 79.7730 against A3's 80.389 and S11's 83.125. Both sentences belong wherever this
arm is reported; the record must not read as though it failed on every target.

## 22.2 The question entry 21 asked, and the answer

§21.2 ran this arm to learn *whether a development-block ablation reproduces as a pre-registered configuration*.
The first reading was that it does not: 35.2285 against A3's 34.3066, 0.92 points worse. **That reading is wrong,
and the lead retracted it on 2026-11-14 at 02:16 EST after verifying the arithmetic independently.**

**A3 transferred. What did not transfer was A3's ensembling luck.**

| | seed 0 | seed 1 | seed 2 | **seed mean** | ensemble | ensembling moved it |
|---|---|---|---|---|---|---|
| `A3` (KD 0.3) | 35.2750 | 34.8164 | 35.5025 | **35.1980** | 34.3066 | **−0.8914** (helped) |
| `context_free` (KD 0) | 34.4697 | 35.0624 | 34.7213 | **34.7511** | 35.2285 | **+0.4774** (hurt) |

At the level the models were actually fitted, `context_free` is **0.447 better** than A3, not 0.92 worse. The
reversal is produced entirely in the averaging step: a **1.3688-point swing** between two configurations whose
seeds are equivalent and whose seed ranges (0.686 and 0.593) are the two tightest of the round.

**Three of the four candidate explanations are excluded by the artefacts**: both evaluations are the same
measurement — experiment `litev2_val_national`, metric mdsa, split val, **n = 1,310**, population **lake**,
**n_groups = 470**, seeds [0, 1, 2], `precision: fp32`, the same cluster bootstrap — so it is not a different row
set or weighting, not an export or INT8 effect (these are pre-export validation numbers), and not a cell the
counted arm cannot see. **It is not the KD difference either**: the only configured difference is `kd_weight`
(0.3 → 0, pinned by `test_context_free_matches_a3_apart_from_kd`), and both measured twins show removing KD
*improving* Secchi — `anchor_lite` 35.702 → 34.971, `A1` 37.624 → 37.318 — as does the per-seed comparison here.
The ensemble-level worsening has the opposite sign from every other measurement of that change.

## 22.3 The systemic finding

Across all **27 arm-target pairs** with per-seed records, the ensembling step moves the score by **−8.956 to
+3.210** (mean −1.694, sd 2.704), and in **6 of 27 pairs it makes the score worse**. On Secchi alone the swing
runs **−0.891 to +0.632, a 1.523-point range — against a median adjacent gap of 0.297 points in the ranking built
on it.** Re-ranking the nine round-2/3 arms by per-seed mean instead of ensemble changes **six of nine**
positions, including the entire top four.

**The selection unit's own variance exceeds most of the gaps it ranks.** This caveat travels with entry 20's
ranking and with every development-block ranking this project reports; it is not a methods-note footnote.

What is **not** concluded: that ensembling is wrong. It helps on average (mean −1.694), and the every-seed rule of
DS-10 is the robust part of the apparatus. The defect is using a **point estimate of a noisy unit** to separate
configurations that differ by a third of a point.

## 22.4 The lead's ruling (2026-11-14, 02:16 EST)

1. **The unit does not change, and it does not change retroactively. There is no re-ranking.** Round 2's selection
   and round 3's result stand exactly as measured under the stamped unit. The reason is recorded because it is the
   point: re-ranking by per-seed mean would put **`context_free` first**, and adopting a measurement after seeing
   that it favours our own arm is comparator-shopping in another guise — the same thing refused to M6 the day
   before.
2. **The refusal costs nothing, and that is stated so a reader sees the protocol finding was ruled on while it
   could not buy us anything.** On per-seed mean `context_free` is 34.7511, still behind `litev2_S10_tabpfn` at
   **34.6463**, which is in the widened applicable list. **The arm fails the Secchi fence on either unit.**
3. **For any future round the unit is reconsidered BEFORE that round's first arm is fitted, and pre-registered
   with its arithmetic** — per-seed mean with its spread, or a paired per-seed comparison, both computable from
   existing artefacts with no fits. Decided on the design, never on a visible leaderboard.

**The honest reading of round 3: `context_free` and A3 are indistinguishable.** Their per-seed difference (0.447)
sits inside both of their own seed ranges (0.686 and 0.593). Neither won.

### 22.4.1 One correction to the fence table, which does not change the conclusion

The lead's working table listed `lite_teacher_s2_imgonly` at 33.3190 ahead of this arm. That row
(`d89d96326ac8`) is **not comparable to it and is not an applicable baseline**: it belongs to experiment
`lite_test` with **n = 247** — a spent v1 **test**-block look, not the national validation block of n = 1,310 —
and the teacher appears in neither the frozen baseline list (`lite_band_ratio`, `lite_gbm_rgbn`,
`lite_gbm_rgbn_ctx`, `lite_loc_knn`, `lite_loc_season_gbm`, `lite_train_median`) nor the widened Q1b list
(S1–S11, P1, P2a/b, P3a/b). It should not appear in a fence table, both because the comparison is not like for
like and because an S2-input teacher on test rows is not something this workstream compares against. **The
conclusion is unaffected**: `S10_tabpfn` at 34.6463 is in the widened list, is on the same rows, and is ahead of
`context_free` on **both** units, so the fence fails either way and the correction rescues nothing.

## 22.5 `gate_context_free` is not run, and why

§21.2 justified the second arm as testing *whether the gate adds anything on top of the change that actually
worked*. After §22.2 the honest statement is that **the change is indistinguishable from the ablation it came
from**, so the premise of the second arm — a working change to build on — is not established. The arm is dropped
for the same reason standalone `anchor_gate` was dropped in entry 21: **a hypothesis that loses its motivation is
recorded as having lost it, not quietly abandoned.** Round 3's cap of 2 is **not spent and is not carried
forward**. Entry 21 keeps its bytes.

## 22.6 What this finding is worth

It is the second measurement-validity result in two days, after M6 reported that 73 % of its error is shared
across unrelated model families. Both say the same thing in different registers: **the things we have been ranking
are separated by less than the noise in how we measure them.** That is a more useful contribution than another
architecture would have been, and it is recorded here as a finding rather than as an incident.

The round-2 frame still travels with every SENTINEL-Lite number: **a context-aware GBM on RGB+NIR came within 0.81
MdSA of our best counted architecture** (`gbm_rgbn_ctx`, 36.511 on Secchi, row `dfbd4e66ca9c`).

## 22.7 Compute and conduct

Round 3 used **0.62 GPU-h** (three fits and one evaluation); the campaign ledger stands at **25.0 of 45 GPU-h**,
nothing open, no non-zero exit. No fit was run for the analysis in §22.2–§22.3: it is computed entirely from
registry rows and run summaries that already existed. Nothing in this entry changes a threshold, a gate, a metric,
a comparator list or a claim rule; the comparator set remains frozen as of 2026-11-12 03:43 EST.
