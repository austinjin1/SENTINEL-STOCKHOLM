# M6 SENTINEL-Hydro, round 3: lead ruling after K2 STOP (2026-12-14)

**The result.** K2 (rows `M6R3/k2`, v11 entry `b8caf5ff09c0`, record `b624debd…`) returned STOP.

| Model | Pooled LORO-dev J_T |
|---|---|
| G1c | 0.1032 |
| G1c-Ta | 0.1056 |
| G2c | 0.1080 |
| Pc-Q | 0.1131 |
| Pc | 0.1139 |
| **C1-B** | **0.1193** |
| R-TDc, better form | 0.1239 |
| Free head B | 0.1377 |

C1-B beat only the better R-TDc form and its own free head. The pass row `f1087c2a53ed` = 0. The input manifest and both guarded checks were clean.

**What the stamped text decides** (amendment §5.1 and §7):
- **C1** stops and is reported. No England number is spent on it, and C3 does not start.
- **C2** has no claim-model eligibility.
- "If C1 fails K2, there is no round-3 claim model, and **T-E stays unseen for a later round**."

**The ruling.**
1. **C2 and X8** are NOT run. With no claim model, they could add only a descriptive number, and the compute is better spent elsewhere.
2. **v12 (the E-1a guard)** is NOT registered this round. The code and the E-1/E-1a rulings are kept for the round that next uses T-E.
3. **England (T-E)** stays unseen. No England label is read.
4. **M6 writes deviations entry 10**, recording:
   - K2;
   - this ruling;
   - the honest round-3 summary: the novelty claim for C1 (δ-A2S-T) is NOT supported on LORO-dev, where tuned GBMs and the regional air2stream baselines are better;
   - the round-4 lessons, as development evidence only.
