# M2 SENTINEL-Orbit: the lead's determination of the claim labels for the v1 main look `M2/test` (2026-12-08)

**The look:**
- FREEZE `81ccfa2a…`, at commit `5441881`;
- claim row `98e4cf7b2c84`, 21:52:46Z;
- seal row `96a6ba36be72`, 22:07:08Z;
- scored 2026-12-08T18:07:02 local, with 4,629 planned rows plus 2 control rows;
- skips row `cd04b6f22ac9`, 21 skips.

The lead read every row below from `results/registry.jsonl`.

## Rows

Differences are SENTINEL − comparator, in MdSA points, with role-block B = 2,000.

**H1, headline chl-a (n 614, 84 role blocks)**

| Row | Comparator | Difference | 95 % CI | p | Seeds better |
|---|---|---|---|---|---|
| `c9512364aa90` | MDN_B | −1.66 | [−9.98, 8.50] | 0.717 | 2/5 (`de6d296158e3`) |
| `d42ae40b7bd0` | GBM | −9.81 | [−20.12, 3.90] | 0.137 | 5/5 (`aef2a8220d74`) |
| `7a3d7de66908` | kNN | −91.98 | [−135.08, −59.83] | 0.0 | 5/5 (`97843256df51`) |

**H2, headline Secchi (n 1,439, 92 role blocks)**

| Row | Comparator | Difference | 95 % CI | p | Seeds better |
|---|---|---|---|---|---|
| `87edaa711b3f` | MDN_B | −3.89 | [−6.60, −1.72] | 0.0 | 5/5 (`d555b71ab585`) |
| `0184f632b481` | GBM | −5.20 | [−8.38, −2.56] | 0.0 | 5/5 (`65d3ad4eb6d1`) |
| `15730048bb02` | kNN | −43.07 | [−68.68, −27.49] | 0.0 | 5/5 (`9bc04d5ec2a6`) |

**TSS and turbidity.** Every CI against MDN_B and against GBM includes 0. The IUT p is 0.772 for TSS and 0.879 for turbidity, so neither passes Holm.

**O19 water-body sensitivity** (`orbit_TEST_dev_v5_wbsens`) agrees in direction and significance for chl-a and Secchi.

## The rule

`orbit_protocol.md` §7a, which follows RESEARCH_PLAN §15.1, says "State of the art" requires all of:
- **H1 holds on the headline cell;**
- the gain holds for ≥ 3 seeds;
- the test was scored once after the freeze.

Otherwise the result is "competitive" (the CI overlaps) or "negative".

RESEARCH_PLAN §15.1(ii) ties the label to the primary-metric improvement, and §15.2 names M2's primary endpoint as headline chl-a. No stamped text defines a "State of the art" label for an H2 target.

## Determination

1. **H1 is not met.** Two of the three CIs include 0 (IUT p 0.717), and only 2 of 5 seeds beat MDN_B. **The v1 look earns no "State of the art" label.** The chl-a result is **"competitive"**.
2. **H2 is met for Secchi depth.**
   - All three role-block CIs exclude 0 in SENTINEL's favour, and Secchi survives Holm across the three H2 targets.
   - All 5 frozen networks beat each comparator (O20 satisfied).
   - The water-body sensitivity agrees.
   - It is reported as **a confirmed secondary hypothesis, "H2 met for Secchi depth"**, not as "State of the art". M2's report that the stamped rules award Secchi "State of the art" is corrected here.
3. **TSS and turbidity: H2 is not met.** Both are "competitive".
4. **Events (E4a)** are descriptive (O16). Secondary test cells and H3 are not evaluated (O17, O18).

**Wording for every report of this look.** Use exactly this text:

> "On unseen lakes in 2024–2025, SENTINEL-Orbit v1 is competitive on chlorophyll-a (H1 not met). For Secchi depth, H2 is met against the published MDN, the GBM baseline and location kNN, with all CIs excluding 0, Holm-corrected, and all 5 networks better."

The look carries no "State of the art" or "first-in-class" label.
