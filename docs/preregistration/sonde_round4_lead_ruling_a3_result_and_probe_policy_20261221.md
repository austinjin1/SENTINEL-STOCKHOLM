# M1 SENTINEL-Sonde, round 4: lead ruling on the A3 result and the probe policy (2026-12-21)

**A3 is complete, 12 of 12, at 6.357 GPU-h against a point estimate of 11 — and the cost bracket was wrong about
its cause, not merely its width.** L2 came in at **0.95× of L1**, cheaper rather than dearer, and the reason
generalises to every remaining Stage-1 line.

## 1. The result

| | L1 mean | L2 mean | range across all 12 |
|---|---|---|---|
| card-held GPU-h per run | **0.597** | **0.566** | **0.392 – 0.734** |

1. **A3 charge 6.357 GPU-h for 11 runs** (6.975 for all twelve including the adopted probe) — **58 % of the point
   estimate and 25 % of its own high.** The lead reproduced the headroom arithmetic:
   `460 − 22.415 − 407 = 30.58`.
2. **12 of 12 complete with identical pinned provenance** — `codepin_row 45b5e760735b`, `pre_review` true,
   `folds_sha256 236091a6cbe366d3…`, `pp_sha256 172e3ac234655a83…` on every run.
3. **The adopted probe artefact is in place** at `fold1/lstm_hourly_L1_t0_s0`, serving as configuration-1 /
   fold-1 / target-0, with **0.618 GPU-h charged to A9 and the artefact credited to A3, both disclosed** as ruled.

## 2. The bracket was wrong about the mechanism, and M1 said so plainly

4. **L2/L1 = 0.95×.** Not inside the 2.0× bracket — **below parity.** Per epoch the two configurations are
   indistinguishable (L1 ≈ 0.085 GPU-h/epoch, L2 ≈ 0.080), so **hidden 128 → 256 does not move wall time at this
   scale.** On this hardware the fits are not compute-bound and matmul width is not the cost driver; what dominates
   is **epochs-to-early-stop, 5–10 across both configurations independently of width.**
5. **M1's own assessment is adopted: the 2.0× end was not conservative-but-right, it was wrong about the cause.**
   Parity was accurate to within 6 % of the actual; the 2.0× end overestimated by 59 %. **A bracket whose upper end
   rests on a mechanism that does not operate is not a bound, and calling it conservative would have been a worse
   error than the number.**
6. **It verified the instrument before quoting the counter-intuitive figure**, with a second helper using different
   date-anchoring — each segment's own start, requiring the candidate inside `[start, exit]`, where the first
   anchored to the exit's UTC date. The two agree on all 11, `card_held ≤ segment_wall` holds on all 11, and every
   run was a single segment so there is no multi-segment undercounting. **A surprising measurement checked against
   a differently-constructed instrument before it is reported is the standard this project wants.**

## 3. RULING: the probe policy changes, because one probe bounds the mean and not the spread

7. **M1's finding is the valuable part and it is adopted in full.** Per-run cost spans **0.392–0.734, a factor of
   1.9**, driven by epochs-to-early-stop rather than by configuration. **The probe at 0.618 happened to sit near
   L1's high end; had it drawn L1/f1/t1 at 0.392, the parity projection would have been 4.7 rather than 7.42 — a
   33 % underestimate.**
8. **RULED: a line is projected from two probes at different folds, or from one probe with an explicit spread
   allowance stated as a factor, never from a single run scaled by the run count.** This binds A4 through A8 and
   any workstream that adopts the probe method.
9. **The spread allowance, where two probes are not run, is the measured 1.9× on the per-run high**, until a line's
   own measurements replace it. A line projected from one probe reports both the point projection and the
   projection at the allowance, and the figure it works to is computed from the latter.
10. **This does not loosen any guard.** `min(own high, own point + headroom now)` is unchanged, recomputed before
    each line starts and as each lands. The probe policy governs the *projection* that feeds the reporting
    duties, not the trigger.

## 4. The lead named the wrong completeness mechanism

11. **The lead asked M1 to verify per-unit completeness "by the `config_store_sha` mechanism … the way you
    established A1's 285 of 285". That mechanism is GBM-specific** — it reads `unit__<config>.json` and `q*.txt`
    boosters, and LSTM fits write neither. **The lead applied a GBM instrument to an LSTM line by analogy with the
    previous line.**
12. **The LSTM analogue is `FIT_DONE.json`, written only on successful completion**, and M1 used it: 12 of 12
    present, 0 missing. **It substituted the right instrument and said why, rather than reporting that the lead's
    check could not be run.**

## 5. M1 corrected its own headroom figure

13. **Its progress helper reported 19.58; the true figure is 30.58.** The helper counted A3's point estimate of 11
    among unfinished lines *while* counting its 6.357 actual in spend — **a finished line double-counted in both
    directions.** M1 found it, named it and corrected it unprompted.
14. **The residual conservatism is retained deliberately:** A9's full point of 4 still counts as unfinished while
    0.618 of it sits in spend, so the figure errs low. Triggers at 30.58: A2 12, A4 35, A5 22, A6 48, **A7 60.6**,
    A8 75 — A7 remains the only headroom-capped line.

## 6. Order

15. **A4 (R-NH × 2) is authorised to proceed in plan order, with two probes rather than one**, at different folds,
    per §3 above. Report both probe costs, the implied line total, the spread across them, and the figure being
    worked to before committing the remaining runs.
16. **Fits only. No scoring, no G-0 number, no claim, no look.** The pin stays pre-review and nothing under
    `sentinel/core` or `sentinel/eval` is touched without the lead announcing it to every workstream whose pin
    covers it.
17. **Round total 22.415 of 460**, all cards free.

## Lesson

**The bracket's upper end was not a safety margin; it was a hypothesis about what makes these fits expensive, and
the hypothesis was false.** Width does not cost anything here — early stopping does, and it varies by a factor of
1.9 across runs that differ in nothing but fold and target. **A projection built from one observation inherits that
observation's position in a distribution nobody has measured**, and the only reason this is a ruling rather than a
58 % overrun is that A3 came in *under*. The next line may draw from the other end.
