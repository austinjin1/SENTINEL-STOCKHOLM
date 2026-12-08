# M6 SENTINEL-Hydro round 3: lead ruling on gate K1 (2026-12-07)

**Facts.** From `hydromet_round3_deviations_01.md` (`dfd55f68…`) D3/D7, and
`$SENTINEL_RUNS/hydromet/round3/gates/stop_rule_K1.json` (written 22:42 EST, before any K1 run).

**The rule.** A K1 pass needs finite gradients through the 730 integrator steps **and** a median of ≤ 0.3 s per step at
batch 256. Otherwise *"one fix is allowed (a new code-pin entry) and the smoke is re-run once; an arm that fails again is
dropped."*

## Ruling: the strict reading applies

**R1. c1_A is DROPPED.**
- At attempt 1 it was assessed: it ran a step and its gradients were NaN. That is a K1 failure by the rule's own first
  condition.
- The one fix was spent (the masked loss, code-pin v2).
- At attempt 2 it failed again, on speed: 0.348 s per step against 0.30.
- The rule does not distinguish causes. A pre-registered stop rule is not re-read after its outcome is known, even when
  the gate is about compute and not a claim.

**R2. c1_B gets its one fix and its single re-run** (attempt 3, final).

The fix:
- removes per-step launch overhead (CUDA graphs, `torch.compile`, or equivalent);
- leaves the integrator's math and the loss unchanged;
- is registered as a new code-pin entry (v3, `pre_review = true`);
- comes with a test that the optimised step reproduces the eager step's loss and every parameter gradient on a fixed
  batch, within fp32 tolerance (rtol 1e-5).

If c1_B fails attempt 3, **C1 is dropped**: there is then no round-3 claim model (amendment §7), and T-E stays unseen.

**R3. The free head mirrors the configuration that proceeds.**
- With A dropped, a C1 claim model can only be B. The free-head ablation must therefore use B's inputs, with the same
  encoder, inputs, heads, loss and data, and a GRU in place of the integrator.
- `free_head_B` gets its first K1 assessment in attempt 3, under the standard rule.
- The neural configurations are C1-B and the free head: 2, within the cap of 3.

**R4. Order.**
- C1-B fits after its fold's clean-stop Q̂ exists in the common schema (D5). K2 is unchanged.
- **Pc may run now** on GPU 8 under code-pin v2 (P3-1).
- **R-TDc** runs once its code is in a registered pre-review entry (v3).
- D6, with Pc's donors including the early-stopping sites, is accepted as conservative against C1.

**R5. Records.** These are stamped together with this ruling: the D1 erratum, the D2 pool rebuild, the D4
supersession and the D7 R-DOT outcome in deviations entry 01.
