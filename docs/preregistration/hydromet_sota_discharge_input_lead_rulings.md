# SENTINEL-Hydro — lead stamp of the discharge-as-input entry, and two rulings

Written by the campaign lead, 2026-11-14 02:02 EST (time from `date` in the same command). **The entry
`hydromet_sota_discharge_input_entry.md` (sha256
`c220463c4d0f9eca3400d0cbf63f213451bd780af319d68fd56772e6a82052ce`, 0444, mtime 2026-11-14 01:58:13 EST) is
STAMPED**, subject to the two rulings below, which are binding and which the entry itself asked for. It was
written from the lead's specification (`c920c1b92f95285d…`) and addendum (`ea77e881798704a6…`). No fit has run.


## 1. The leaked stopping iteration: the workstream's refusal is upheld

**Verified in the source, not accepted from the report.** `sentinel/hydromet_sota/gbm.py` states it in its own
docstring — *"Fits the full model (early-stopped on inner sites' discharge)"* — builds the stopping set as `vs, vt
= _q_rows(aux_q, inner_idx, …)`, and then sets every fold model's `n_estimators` from the resulting iteration
(`n_estimators=max(it, 10)`). `qstack_info.json` records **n_inner_rows = 712,559** for all three seeds and
`best_iteration` **755 / 649 / 411** — three different values, so the quantity is demonstrably data-dependent
rather than a constant that happens to be written there.


**The ruling: the refusal stands, and the rebuild is authorised.** No inner row entered training and no
temperature or DO label was touched, so the leak is one scalar. It is small. It is also **selection on the
decision cell**, and the inner split is precisely the cell this experiment decides on. The whole purpose of this
work is to produce a number that survives a hostile reader; a hostile reader who finds a hyperparameter tuned on
the decision cell stops reading there, and is right to. Rebuild Q̂ with the stopping set drawn from held-out
**fit** basin groups, everything else identical, written **beside** the originals and never over them.


The existing artefacts are a smoke check only, labelled `qhat_leaky_stop`, and **no number they produce may be
quoted as a result**. That the workstream found this itself, in a pathway it wanted to use, and declined to use
it, is the behaviour that makes the rest of its reporting worth believing.


**On scoring both and reporting the difference: not by default, but hold it as a contingency.** The entry is right
that it doubles step 1 and should not be the default. One refinement: **if step 1 clears the bar**, measure it
then. A positive result will be read by someone who asks what the clean rebuild cost, and the answer "we never
measured" is weaker than a number. If step 1 misses the bar, the question is moot and the comparison is not run.


## 2. The comparability question: the workstream does not compute the bar

**The entry is right to refuse, and the refusal is the correct call.** The bar is **0.10958** — `g1.sel`'s 3-seed
mean (rows `bb41e4263398` / `e370326c424b` / `5f702b67b37e`), which the lead re-derived from the registry with
superseded rows dropped, together with `g2.sel` 0.10976, `rtd.fixed` 0.12085 and `p.fixed` 0.14544. A claim must
beat all four, and **G1 binds** at 0.01040 below our 0.11998 claim form, 8.67% of it.


**Ruled: the lever engineer does NOT compute the claim-form J_sonde.** It is produced by the same code and the
same rows that produced G1's figure; the lever engineer supplies the members and their inner-row predictions and
nothing more. The reason is the one the entry gives, and it is the same objection the lead upheld for the joint
validation step: **where a cell-entry rule makes the row set a function of the model set, a statistic recomputed
by a different path is not the same statistic**, and a comparison between them is not a comparison. A number that
beat 0.10958 under a differently-standardised recomputation would be worse than no number, because it would look
like a result.


If the arch-v2 engineer cannot produce it, **the lead runs the arch-v2 scorer directly** rather than delegating
the recomputation. The lever engineer's parallel figure — primary inner MSE of the flow-scaled member against the
unscaled one, on its own cell in its own metric — **is permitted and wanted**, and must carry in its own row and
every sentence that it is not the bar.


## 3. What the stamp covers, and what it does not

**Authorised: step 1 only** — the rebuilt Q̂ and the two flow-scaled physics members (`air2stream_q_regional_ws`
and `dosat_ratio[air2stream_q_regional]_ws`) against their unscaled counterparts on identical rows, inner split
only, CPU, ≤ 6 threads, sequential. The declared expectation of ≈ 2.4 h and the **bound of 5 h** are accepted as
derived from this machine's own logs. `stop_rule.json` is written with its arithmetic **before the first
calibration** and the lead checks its mtime against the first fit's start, as with D2's rule at 14:39:32 against a
first fit at 14:39:45.


**Not authorised:** step 2 (the oracle), which is contingent on step 1 failing and needs a further stamp; any
validation, test, track-N or England number; any claim. **G-DO stays closed** whatever this returns. **DO remains
out of scope and is reported as unanswered, not negative** — the diagnostic returned *not computable* at 13 basin
groups against a minimum of 15, and no sentence may treat that as "no effect".


The entry's own standing bounds are adopted: the inner split decides nothing about validation or test performance;
the references-only stack and the G1/G2 single references are reported wherever an arm's number is reported; and
the result is reported whatever it returns, a null included.


## 4. On the correction the entry carries

§7 originally gave "about 1.4 h per seed" from recollection, with a 4.5 h expectation and an 8 h bound. The
workstream checked it against the logs, found 34.7–40.8 min per seed, replaced the figures and **left the error
visible in the file** rather than fixing it silently. That is the third time in two days a workstream has
volunteered an error the lead would not otherwise have found, and it is the reason the declared cost in this entry
can be relied on. Recorded, with no ruling needed.


Asserted against 88,850 registry rows and the source by the generator of this file, which refuses to write if any
check fails: the entry's hash and read-only mode; the three source facts that constitute the leak; `n_inner_rows`
= 712,559 on all three seeds with three distinct `best_iteration` values; and all five comparator figures to
within 5e-5, with G1 confirmed as the binding one.

