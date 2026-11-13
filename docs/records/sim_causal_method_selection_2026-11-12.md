# Methodological record: the causal method was selected on an uncorrected number — 2026-11-12

**Workstream:** SENTINEL-Sim (Goal 3), causal-discovery claim ladder.
**Status:** finding about our own process. Not a result about rivers. Recorded at the lead's instruction as a
standalone record rather than as a line inside `docs/preregistration/sim_protocol.md` §12, because every place
the superseded figure appears has to carry the corrected one beside it.

## The finding in one sentence

LPCMCI was chosen as the rescue method for causal-ladder step 1 on a simulation-recovery figure of
**recall 0.80 / FPR 0.057** that was measured **without FDR correction**; the corrected figure is
**recall 0.667 / FPR 0.0175**, which fails the pre-registered gate, and the correction was made for an
unrelated reason rather than to explain the failure.

## What the numbers are

| Figure | Run | FDR applied to graphs? | Recall | FPR | Gate (recall ≥ 0.8, FPR ≤ 0.05) |
|---|---|---|---|---|---|
| **Superseded** | v1 dev, 10 synthetic sites, 2026-10-25 | **No** — uncorrected, links accepted at `pc_alpha` 0.01 | **0.80** | **0.057** | fails on FPR; recall exactly at the boundary |
| **Corrected** | confirm2, 18 of 20 synthetic sites, 2026-11-08/12 | **Yes** — BH over every tested link, `fdr_q` 0.01 | **0.667** | **0.0175** | **fails on recall** |

The correction bought precision (FPR 0.057 → 0.0175, precision 0.923) and paid in recall (0.80 → 0.667). That
trade is the expected behaviour of multiple-testing control; the point of this record is that the number the
method was *selected on* did not include it.

## Why the correction was made

The FDR-BH graph pruning was implemented on 2026-11-08 to fix **blocking item A1** of the analysis-code review
(`REVIEW_REPORT_PRE_TRAINING.md`, "Sim — analysis addendum"): tigramite's `fdr_method` argument adjusts only the
returned p-matrix, so links were being accepted at the uncorrected `pc_alpha` in **every** method, Bagged-PCMCI+
included. The fix was made because an independent reviewer found the bug, **before** any LPCMCI confirm run
existed and without reference to LPCMCI's performance. It is not a post-hoc adjustment invented to explain a
failure. The same correction was applied uniformly to PCMCI+, Bagged-PCMCI+ and J-PCMCI+.

## Why it matters for the selection

The decision path recorded in `sim_protocol.md` §12 v1.4 (2026-11-08) chose LPCMCI as the one pre-declared
method cycle after Bagged-PCMCI+ failed the gate. The stated reason was that LPCMCI is built for latent
confounders, and the supporting evidence was the v1 figure of recall 0.80 — the only configuration that had
reached the recall threshold at all. **That figure was inflated by uncorrected multiple testing.** Had the
corrected figure been available on 2026-11-08, LPCMCI's recall would have read 0.667 and there would have been
no empirical basis for expecting it to clear 0.8.

Separately, the structural miss that caused the original failure was never addressed: the links that go
undetected are the dissolved-oxygen deficit links that share latent metabolism (`sw→dmin`, `logq→dmin`,
`tw→dmax`), and they remain undetected under LPCMCI. The method was selected to fix exactly that, and did not.

## The arithmetic that closed it

The confirm2 run was stopped after 3.5 days with 18 of 20 sites complete (see
`sim_protocol.md` §12 and the handoff note). Scoring the 18 completed sites gives 132 true positives against 198
true links. The two unfinished sites carry about 22 further true links. Even if both had recovered **every** true
link with **zero** false positives, pooled recall would reach `154/220 = 0.700`. Clearing 0.8 would have required
176 true positives from 220 links, i.e. 44 true positives out of 22 available.

**The run could not have passed the gate no matter how long it was left to run.** That was true before the job
started. It is the difference between "we ran out of patience" and "the result was determined in advance", and it
is why the ladder cap below is a finding rather than a timeout.

## Consequence

Causal-ladder step 1 is failed for every method tried. Under the lead's decision of 2026-11-12, real-data causal
links are **capped at rung 2 and labelled "method failed simulation recovery"**. No causal claim above rung 2
appears anywhere in the project, and the cap is stated wherever those links appear, not in a footnote.

## Where the superseded figure must carry the correction

Any text quoting LPCMCI recall 0.80 / FPR 0.057 states the corrected 0.667 / 0.0175 beside it and links here:

- `docs/preregistration/sim_protocol.md` §12 (v1.4 decision path, v1.6 outcome)
- `docs/handoff/sim.md` ("Open issues": "LPCMCI rejects our link assumptions, so it runs unconstrained")
- `results/registry.jsonl` — rows with `experiment="causal_step1_recovery"`, `model="lpcmci_unconstrained"`,
  which carry `lpcmci_unconstrained_uncorrected=True`; the corrected rows are `model="lpcmci_fdr"`
- any paper or model-card text on the causal ladder

## Artifacts

- Corrected per-site graphs: `$SENTINEL_RUNS/sim/causal_synthetic/lpcmci_a0.01_q0.01/confirm2/graphs_lpcmci_fdr_site*.npz` (18 files)
- Scoring script (read-only, writes nothing): `scripts/eval/score_lpcmci_partial.py`
- Superseded v1 run: `$SENTINEL_RUNS/sim/causal_synthetic/v1_a0.01_graphs_unFDR/step1_results.json`
- A1 fix: `sentinel/analysis/causal/discovery.py::fdr_prune`, `tested_mask`, `bh_adjust`; test
  `tests/test_sim_analysis.py::test_fdr_prune_removes_links`
