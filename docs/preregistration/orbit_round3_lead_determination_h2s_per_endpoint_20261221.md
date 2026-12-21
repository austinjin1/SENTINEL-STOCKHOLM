# M2 SENTINEL-Orbit, round 3: lead determination on the per-endpoint H2-S arms (2026-12-21)

**The change is NOT kept. The hypothesis was sound, it was tested properly, and it is refuted by measurement —
and the decisive fact is that it degrades the labelled endpoint to buy nothing.**

## 1. The hypothesis and its refutation

1. **The hypothesis was the lead's:** TSS and turbidity receive no model-selection signal — `select_targets:
   [chla, secchi]`, `KILL_TARGETS = ("chla","secchi")`, `SELECT_TARGET = "chla"` — so **a head nothing selects on
   is not a fair test of the architecture**, and their shortfall against the retrained MDN_B might be a selection
   artefact rather than a limit.
2. **It is refuted.** Selecting directly on each head, with byte-identical pretrained weights per seed, identical
   normalisation and identical fit and inner cells, moved each endpoint by about **0.3 MdSA points in an
   inconsistent direction**:

| cell | target | ΔMdSA | Δr² log10 | Δr² physical |
|---|---|---|---|---|
| valxval_lake | TSS | −0.28 | +0.0060 | −0.0006 |
| valxval_lake | turbidity | **+0.20** | +0.0037 | +0.0006 |
| valxany_lake | TSS | **+0.32** | +0.0022 | −0.0065 |
| valxany_lake | turbidity | −0.34 | +0.0041 | +0.0018 |

3. **The sign flips between cells on both endpoints. That is noise, not an effect.** The shortfall against MDN_B is
   therefore **not** a selection artefact, which is exactly what the experiment was built to determine.
4. **The attribution is clean and that is what makes the negative result worth its GPU time.** `pretrain_key` does
   not hash `select_targets`, so the new arms reused A0's cached weights byte-identically per seed. **The only
   difference anywhere in the pipeline was which target drove early stopping**, so a non-effect here is a
   non-effect of selection and of nothing else.

## 2. The decisive reason not to keep it: chl-a is the casualty

5. **Both arms are about 1.37 MdSA worse on chl-a** on `valxval_lake` — 50.29 and 50.28 against 48.92.
6. **On `valxany_lake`, `a0_tss` loses chl-a's resolvable margin over MDN_B**: −4.25 [−7.28, −0.99] at p 0.019
   becomes **−3.88 [−6.65, +0.09] at p 0.058 — the interval now touches zero.** `a0_turb` keeps it only narrowly at
   −3.51 [−6.55, −0.20], p 0.042.
7. **chl-a is the labelled endpoint.** Its "State of the art" determination (row `60baad57f53c`) rests on every
   role-block CI excluding zero. **A change that moves a labelled endpoint's interval onto zero, in exchange for a
   non-effect on two descriptive endpoints, is not a trade this project makes** — and it would have been invisible
   had the lead not required Secchi and chl-a to be re-measured under the changed selection rather than assumed
   unaffected.
8. **Secchi held and is not the casualty**, against the lead's expectation: `a0_turb` 24.33 with r² log10 **0.8087**
   against the 0.8066 reference, and both arms keep the resolvable Secchi advantage over MDN_B (p 0.003, 0.000,
   0.000, 0.000). **The endpoint the lead flagged as having most to lose lost nothing; the one it did not flag is
   the one that paid.**

## 3. Turbidity in physical units: the finding under the finding

9. **The per-endpoint head improved turbidity's log10 r² by +0.0037 and left its physical r² at 0.01.**

| model | r² log10 | **r² NTU** |
|---|---|---|
| MDN_B retrained | 0.6725 | **0.0396** |
| MDN_B+GBM (R-10) | 0.6740 | **0.0204** |
| a0 frozen | 0.6263 | **0.0143** |
| a0_turb (new) | 0.6300 | **0.0149** |
| global median (floor) | −0.0947 | −0.0384 |

10. **In NTU, no model — ours or the published one — explains more than about 4 % of variance** on `valxval_lake`,
    or 9 % on `valxany_lake`, against a floor of −0.04. **The 0.63 reads as skill only because the log transform
    compresses a heavy tail.**
11. **This is turbidity-specific and that distinction matters.** TSS physical r² is 0.55–0.68 and Secchi's is
    0.70–0.74 — those endpoints are genuinely predictable in physical units. **Turbidity is not, on this data, by
    any model including the published one.** It explains why there was nothing for selection to recover.
12. **RULED: any turbidity figure this project reports names its metric space, and a log-space r² for turbidity is
    reported with the physical-space figure beside it.** A reader shown 0.63 without 0.01 has been misled by a
    true number.

## 4. Determination

13. **The change is NOT kept and no H2-S per-endpoint arm enters any freeze, selection or claim.** `a0_tss` and
    `a0_turb` are a **measured dead end**, recorded as such.
14. **The files stay in place rather than being reverted**, and the reason is reproducibility, not convenience:
    pin `4a32a482255b` references the two YAMLs, the arms are not selection candidates, `ORDER` appends them after
    the existing four and `SELECT_TARGET`/`SELECT_CELL` are unchanged, so they cannot contaminate the §3.6 order.
    **Deleting the code behind a measured negative result makes the result harder to reproduce than it is to
    carry.** They are barred from use, not erased.
15. **The 18 development networks under `a0_tss/` and `a0_turb/` are retained** and are **not** to be cleaned up
    without checking them against every code pin first, per the standing rule. Pin `4a32a482255b` references the
    YAMLs, not the network files.
16. **Configuration count is disclosed as 11**, not §2.3's stamped 9, wherever the count is stated, with the reason
    and with the fact that the new arms cannot contaminate selection. `configs_tried.jsonl` moved 617 → 655 lines.
17. **Nothing here is a claim.** H2-S stays DESCRIPTIVE under R-18, stamp `3d929d5e78e7`; every figure is
    validation; the M2S/test block was not read or rescored; and frozen `units_val/rows_a0.parquet` is untouched at
    its 9 December mtime, with new rows in `units_h2sdev/`.

## 5. A fourth self-match, reported against itself

18. **The completion watcher the workstream reported as armed was not functional.** Its `pgrep -f` pattern matched
    its own command line, so it waited on itself, never fired, and was still running with an empty output file when
    the lead's message arrived. **It learned its chains had finished from the lead, then verified from disk.**
19. **This is the fourth instance of a `pgrep` pattern matching the instrument that issued it** — after M5's
    `pgrep -fc`, the lead's own process tally, and M1's. It is now in standing note `5571d47cb15e`, and this
    instance adds the sharper form: **a watcher that waits on itself reports armed and is not.** The verification
    stands on its own — 18 networks with `DONE` and `preds.npz`, 18 × exit 0 in the chain logs, seeds matching A0's,
    four base targets throughout — but the watcher claim was wrong when made and was retracted by its author.

## Lesson

**A head that nothing selects on turned out to be a fair test of the architecture after all.** The hypothesis was
reasonable, cheap to test, and wrong — and testing it cost 18 networks and bought three things worth more than the
fit would have been: the TSS and turbidity shortfall is not a selection artefact, turbidity has no physical-space
skill in any model including the published one, and a selection change aimed at two descriptive endpoints quietly
moved the **labelled** endpoint's interval onto zero. **The last of those was only visible because the ruling
required re-measuring the endpoints the change was not aimed at**, which is the part to keep: a change is not
characterised by what it was intended to move.
