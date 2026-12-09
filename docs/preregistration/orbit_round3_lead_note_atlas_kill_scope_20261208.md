# M2 SENTINEL-Orbit, round 3: lead note on the scope of the Atlas §2.3 kill result (2026-12-08)

**The result.** The pinned kill stage ran under pin `7bd4ec1a8253`, with control row `42bd8fd2fa0a`. It registered:

| Row | Content |
|---|---|
| `82fe5c7982bc` | chl-a, Atlas − v1 = +4.03 MdSA points, CI [−1.50, 10.29], n = 1,374 |
| `e40a85f7ce77` | Secchi, Atlas − v1 = +0.03, CI [−2.43, 1.75], n = 2,311 |
| `e1f42e0a773e` | `kill_rule_passed` = 0 |

Atlas's gains are −4.03 and −0.03 points, where ≥ +2.0 is required on both. The lead read these rows from the registry.

**The scope, read from the stamped text and the pre-data documentation only.** No K2 number exists.

1. **What the kill result removes.**
   - Amendment §2.3: "Atlas enters the stamped §3.6 v2 selection … It is carried only if" it passes the §3.7 / R-18a rule.
   - The failed rule removes Atlas from the §3.6 v2 selection, and so from `M2S/test`.
   - Under §3.7, all of Atlas's validation results are still reported.
2. **Test-L keeps its own gate.**
   - Amendment §6: `M2L/test` "runs only if Atlas passes K2: every seed unit beats every claim comparator on the Landsat validation cell".
   - The reviewed and pinned selection script stated the same division before it read any value (docstring, stages `kill` and `k2`).
   - The two gates ask different questions:
     - the kill rule compares Atlas with the Sentinel-2 v1 on the S2 validation cell;
     - K2 compares Atlas with the Landsat claim comparators on the Landsat validation cell, where v1 does not apply.
3. **So K2 runs as stamped.**
   - It runs under the pinned script, once the v1+viewA GBM family is complete.
   - Skipping it now would be a deviation chosen after a validation result.
   - If K2 fails, Test-L does not run and is reported as not run.
   - If K2 passes, Test-L follows its own conditions: the D3 comparators reviewed and fitted, its own FREEZE, after `M2S/test` is sealed.
