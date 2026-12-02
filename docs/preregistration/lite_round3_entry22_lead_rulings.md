# SENTINEL-Lite — lead stamp of entry 22 (round 3's arm and the selection-unit finding)

Written by the campaign lead, 2026-11-14 02:15 EST (time from `date` in the same command). **Entry 22
(`lite_round3_record_20261114.md`, sha256 `67a5689b5bcdf5c5a8646d19c2cf34afa9bcbfec53a1be9f2862a605d36acb5a`, 123
lines) is STAMPED.** Entry 21 keeps its bytes at `30eb9cfa05bcf9cb…`, verified. The round is closed. No arm is
authorised and none is proposed.


## 1. The round's outcome, stated plainly

`context_free` **fails the H1 Secchi fence**, which is the fence that governs, and **holds the best turbidity of
any arm or comparator in either round** (79.7730 against A3's 80.389). Both sentences travel together.
`gate_context_free` is dropped because §22.2 removed its premise — the change it was to build on is
indistinguishable from the ablation it came from — and the cap of 2 is **not spent and not carried forward**. **No
arm of round 3 earned a label.**


## 2. The lead's retraction, recorded as the entry records it

I ruled on 2026-11-14 that the ablation "does not reproduce as a pre-registered configuration". **That ruling was
wrong and I retracted it at 02:16 EST after verifying the arithmetic myself.** A3 transferred; what did not
transfer was A3's ensembling luck. Per seed, `context_free` is **0.447 better** than A3 — the opposite sign from
the headline — and the entire 0.92-point reversal is produced in the averaging step, a 1.3688-point swing between
configurations whose seed ranges are the two tightest of the round.


The workstream reached that by excluding three of my four candidate explanations **from the artefacts** — same
experiment, metric, split, n = 1,310, 470 groups, fp32, same bootstrap — and then excluding the KD explanation by
its **sign**, since every other measurement of removing KD improves Secchi. That is a better piece of work than
the ruling it corrected.


## 3. The ruling on the selection unit, and why its timing is the point

**The unit does not change and nothing is re-ranked.** Round 2's selection and round 3's result stand as measured
under the stamped unit. **Re-ranking by per-seed mean would put `context_free` first** — which is precisely why
the refusal is recorded rather than assumed. Adopting a measurement after seeing that it favours our own arm is
comparator-shopping in another guise, and it is the same thing I refused SENTINEL-Hydro the previous day when a
weaker single baseline was available to it.


**The refusal costs nothing, and the entry says so.** On per-seed mean `context_free` is 34.7511, still behind
`litev2_S10_tabpfn` at 34.6463, which is in the widened applicable list and on the same rows. **The arm fails the
fence on either unit.** A reader should be able to see that the protocol question was settled at a moment when
settling it could not buy us anything — that is what makes the ruling worth something.


**For any future round the unit is reconsidered before that round's first arm is fitted, and pre-registered with
its arithmetic.** Per-seed mean with its spread, or a paired per-seed comparison; both computable from existing
artefacts with no fits. **Decided on the design, never on a visible leaderboard.**


## 4. The correction to the lead's fence table, which is the lead's error

§22.4.1 corrects me and is right. I listed `lite_teacher_s2_imgonly` at 33.3190 as ahead of this arm. That row
(`d89d96326ac8`) is experiment **`lite_test`**, split `test_time`, **n = 247** — a spent v1 **test**-block look,
not the n = 1,310 national validation block — and the teacher is in neither the frozen baseline list nor the
widened Q1b list. I verified all of that directly. There are in fact **two** teacher rows (n = 321 at 36.2010 and
n = 247 at 33.3190), so selecting one of them was arbitrary as well as incomparable.


**The error is mine and it is the familiar one**: I grouped Secchi models by a name prefix without filtering on
experiment or row count, and so compared a 247-row test-block number against 1,310-row validation numbers. That is
the loose-filter class this campaign has logged repeatedly, and logging it again against myself is the only thing
that keeps the rule credible. **Four** applicable models are ahead of `context_free` on the same rows, not five.


The workstream's handling is the part worth keeping: it raised a correction that could have looked like special
pleading **and carried its own refutation in the same paragraph** — `S10_tabpfn` is in the widened list, on the
same rows, ahead on both units, so the fence fails either way and the correction rescues nothing. A correction
that argues against its own advantage is one a reader can trust.


## 5. What this round contributes

The second measurement-validity finding in two days, beside SENTINEL-Hydro's result that 73 % of its error
variance is shared across three unrelated model families. Both say the same thing in different registers: **the
differences this project has been ranking are smaller than the noise in how it measures them.** On Secchi the
ensembling step swings 1.523 points against a median adjacent ranking gap of 0.297, and six of nine arms change
position under a defensible alternative unit.


That is worth more to the write-up than another architecture would have been, and it is to be reported as a
finding rather than as an incident. The round-2 frame still travels with every SENTINEL-Lite number: a context-
aware GBM on RGB+NIR came within 0.81 MdSA of our best counted architecture.


## 6. What this stamp does not do

It authorises no arm, no fit, no look and no claim; it changes no threshold, gate, metric, comparator list or
claim rule; the comparator set stays frozen as of 2026-11-12 03:43 EST; and it does not reopen entry 19, entry
20's selection or entry 21, each of which keeps its bytes. Round 3 is closed with **no label earned**.

