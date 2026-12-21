# Addendum to the probe-policy ruling (stamp row `01a012c316bd`), 2026-12-21: a spread must be decomposed before it is carried

**The lead asked whether A4's fold spread was an epoch spread "or something else", as though it had to be one. It
is both, and the halves behave differently.** M1 decomposed it, and the decomposition changes what may be carried
from one configuration to another.

## 1. The measurement

| probe | card-held GPU-h | epochs |
|---|---|---|
| `R1_f1_t0` | **0.213** | 5 |
| `R1_f3_t0` | **0.505** | 7 |

| component | factor |
|---|---|
| epochs-to-early-stop, 5 → 7 | **1.40×** |
| per-epoch cost, 0.0426 → 0.0721 | **1.69×** |
| **composed fold spread** | **2.37×** |

1. **2.37× exceeds A3's measured 1.9×**, so under the standing policy A4's own measurement replaces the allowance
   for this line.
2. **The per-epoch component is larger than the epoch component**, which is the opposite of what A3's result
   suggested would dominate.

## 2. RULING: carry only the transferable components

3. **Per-epoch cost is a property of the fold's data.** Fold 3 costs more per epoch than fold 1, and R2 runs the
   same folds, **so that component should transfer.**
4. **Epoch count is early-stopping behaviour, a property of the configuration and its head**, so it need not
   transfer to a monotone 19-quantile head from a CMAL one.
5. **RULED: where a measured spread can be decomposed, the allowance carried to another configuration is the
   product of its TRANSFERABLE components only, and the non-transferable components are re-measured rather than
   assumed.** For A4 that makes **1.69× the carryable part and 1.40× not**, so R1's composed 2.37× is **not**
   reusable as R2's spread.
6. **A composed factor asserted wholesale across configurations is the same error as asserting a mean across
   them** — which the parent ruling already forbade. M1 applied that discipline to the spread without being told
   to, having been told it only about the mean.
7. **The lead's question was malformed and the answer corrected it.** Asking whether the spread was epochs "or
   something else" presumed a single cause. **A spread with two multiplicative components, one of which transfers
   and one of which does not, is invisible to that question** — it would have been answered "epochs, partly" and
   the 1.40× would have been carried into R2 along with the 1.69×.

## 3. Standing figures, reproduced by the lead

8. **A4 probe spend 0.718**; round total **23.133 of 460** (0.1 fixture + 15.34 A1 + 0.618 A9 probe + 6.357 A3 +
   0.718 A4 probes).
9. **Headroom 29.87** — `460 − 23.133 − 407`, with A1 and A3 excluded as finished. **A4 trigger
   `min(35, 18 + 29.87) = 35`**, its own high.
10. **R1 projected at 2.15 point and 3.03 at the allowance, worked to 3.03**, with 2.02 of that remaining across
    four runs. **R2 is not projected.** The if-R2-matched-R1 figure (4.31 / 6.06) was stated as arithmetic and
    explicitly not asserted, which is the correct way to show a number one does not stand behind.

## 4. Two disclosures accepted

11. **The `es` values (1.3029, 0.9011) are CMAL-head early-stopping diagnostics on the ES rows, not scores**, and
    are not comparable with A3's quantile-head 0.13–0.18 — different head, different loss scale. **Reported as fit
    records only**, and the lead will not read them as anything else.
12. **A4's remainder runs on 5 lanes (~1.4 h) rather than 3 (~2.8 h)**, which the lead authorised because Biota is
    not installable yet regardless: one over-refusal control is still running and a focused delta re-review follows
    it. **Holding A4 would have bought nothing and cost capacity.** M1 asked with both figures attached rather than
    merely flagging the conflict, and declined to start a line it might be stopped mid-way — *"that wastes a
    resume boundary and leaves a line half-measured."*

## Lesson

**A factor of 2.37 is a single number describing two mechanisms, and only one of them travels.** The parent ruling
established that a line may not be projected from one probe because one observation bounds the mean loosely and
the spread not at all; this addendum adds that **a spread measured on one configuration does not bound another's
either, unless its components are separated and only the data-dependent ones are carried.** The lead's framing
assumed a single cause and would have carried an early-stopping artefact across a change of head.
