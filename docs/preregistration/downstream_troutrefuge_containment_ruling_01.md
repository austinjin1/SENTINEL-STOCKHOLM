# AEGIS-TroutRefuge (D7) — lead ruling on the containment fix review

Written by the campaign lead, 2026-11-13 23:26 EST (time from `date` in the same command). The independent review
of the containment fix reached verdict **`fix_then_rereview`** (`review_01.md`, sha256 `0d3ab7d159e598f1…`), with
two blocking findings and three items asking for a lead ruling. **Its agent then died on an API rate limit before
folding in its own mutant results**, leaving `MUTANT_RESULTS_PLACEHOLDER` in §4 and no `review_01.json`. The lead
completed the mutant assessment from the surviving `mutants_result.json` (sha256 `8c7bafadcca1e44f…`) and rules on
all five items here. **The review is accepted: the fix does not yet go to a re-look.**


## 1. What the mutants establish

**21 mutants, 13 killed, 8 survived.** The core containment is genuinely tested: every mutant that removes the
containment outright, misreports a skip as scored, drops the failure record, or removes the primary empty-check
**dies** — `M02`, `M03`, `M04`, `M05`, `M06`, `M12`, `M13`, `M15`. That is the part of the fix the re-look ruling
demanded, and it holds.


**But eight survived, and four of them matter enough to block.** A surviving mutant is a change to the code that
no test notices:


- **`M20_mask_ignores_missing_temperature`** — the evaluation mask that caused the original abort can be changed
to ignore the missing-temperature condition and no test notices.

- **`M10_numeric_rows_dropped_from_seal`** — numeric rows can be dropped from the seal undetected.

- **`M16_sealed_rows_numeric_hardcoded_zero`** — the sealed-row count for the numeric track can be hardcoded to
zero.

- **`M17_tracks_sealed_hardcoded`** — the tracks-sealed field can be hardcoded.


**`M20` is the one that decides this ruling.** The evaluation mask whose emptiness spent the first look can be
altered to ignore the missing-temperature condition and **the suite stays green**. The fix added containment
around that mask without adding a single test that pins what the mask *is*. That is the governing defect class —
*a code path exercised only where it cannot fail is not tested* — reappearing **inside the fix for that very
defect.** `M10`, `M16` and `M17` are the seal and count fields a reader uses to confirm a look was complete, and
each can be falsified without a test objecting.


## 2. The two blocking findings: both confirmed, both must be fixed

**B1 — the brief crashes on a skipped numeric track, and the crash is certain on the re-look.** The brief reads
`cqr_margin_c`, `models` and `pi90` unconditionally, and a skip record carries none of them. The reviewer executed
the expression against both the skip and the failure record: `KeyError: 'cqr_margin_c'`. The look itself would
survive — results, rows and `SCORED.json` are already written — but the process exits non-zero with a traceback
and **the brief for the two primary tracks is never printed**. That is the failure of the second half of the rule
I wrote: *each track's failure is contained to that track, and the look proceeds **and reports the others***.
Containment that silences the report is not containment. And because the mask is **declared** to select zero rows
on the re-look, this crash is not a risk — it is a certainty. The script is inside the frozen closure, so it must
be fixed and the candidate regenerated.


**B2 — the summary says `"scored"` when the scoring step failed.** The `or` chain takes the predictions step's
truthy `"scored"` and never reaches the scoring step's `"failed"`, so `results.json` can contradict itself:
`secondary_tracks.numeric == "scored"` while `numeric.status == "failed"` and `failures` holds `numeric/scoring`.
The existing test passes only because it stubs the predictions step as `skipped` — the one combination where the
bug cannot show. **A results file that contradicts itself must not be frozen behaviour.** Fix it as the worst of
the two steps, and change the stub to a *scored* predictions step so the test can fail.


## 3. The three rulings

**R1 — `contained` must re-raise a guard refusal. Ruled: yes.** `ProtectedDataError` subclasses `RuntimeError`, so
today it is swallowed as if it were a defect in the track. **A guard refusal is not a track failure.** Containment
exists so that a *computational* failure in a descriptive track cannot cost the primary result; it must never make
*"you may not read this data"* indistinguishable from a bug in the arithmetic. If a guard refuses, the look stops,
loudly. Record it in the protocol text beside the `KeyboardInterrupt`/`SystemExit` exemption.


**R2 — the contained record must not carry raw exception text. Ruled: yes, redact.** Record the exception
**type**, and a first line only if it contains no digit; if it does, replace the message with `<redacted: message
contained digits>`. A test must feed a value-carrying message. The reason is precedent in both directions: I
required of the abort record that **no decimal number appear anywhere in it**, and this campaign has already
logged *"a parse whose error path printed a protected value with no test guarding it"*. The contained record goes
into the **published** results file and deserves at least the discipline I imposed on a file nobody publishes.


**R3 — the uncontainable crash. Ruled: option (i) for this re-look, option (ii) as a design change afterwards.**
The reviewer is right that no Python `except` can contain a segfault or an OOM kill in LightGBM native code, and
right to refuse to decide it. My ruling is to **record the residual explicitly in the new freeze and proceed**,
because on *this* re-look the risk is demonstrably nil — the mask is declared to select zero rows, so the skip
returns before any LightGBM call is made. Reordering so the primary tracks seal before any secondary computation
is the better design and I am adopting it **as a requirement for the next round, not for this one.** D7 has
exactly one re-look, and making an unreviewed structural change to single-look machinery in order to close a
residual that is provably zero on this run would be trading a certainty for a speculation. This lowers no bar: the
residual is written into the freeze where a reader will find it, rather than left unstated.


## 4. What must be true before the re-look

(a) **B1 and B2 fixed**, the brief built from `status` and surfacing `secondary_tracks` on the console, the
summary computed as the worst of the two steps, and the brief extracted into a function with unit tests feeding it
a skipped, a failed and a scored numeric record.

(b) **R1 and R2 implemented**, each with the test that would have caught it.

(c) **Tests that kill the four blocking survivors.** `M20` above all: pin the mask definition — role `test`
**and** month July–August **and** field temperature present — and assert both counts it selects, the 884 rows on
validation and the **zero** rows on the test cycle that condition (b) of
`downstream_troutrefuge_relook_ruling_01.md` requires be declared in the freeze before the look. Then `M10`,
`M16`, `M17`: the sealed-row counts and the tracks-sealed field must be **derived from the sealed artefacts** and
tested against a case where a hardcoded value would differ.

(d) **The remaining four survivors** — `M01`, `M09`, `M11`, and `M21` — fixed or recorded with a reason. `M21` is
discharged by the R3 ruling: the breadth of the catch stays as it is and the residual is recorded. The other three
need a test or an explicit note saying why not.

(e) **A scoped re-review** of the fix and the regenerated candidate, and only then the lead's FREEZE file and the
single re-look. The re-review must be told that `review_01.json` was never written and §4/§5 of `review_01.md`
carry placeholders, so it does not mistake an incomplete review for a passed one.


## 5. What this ruling does not do

It does not authorise the re-look, does not write a FREEZE, and does not alter
`downstream_troutrefuge_relook_ruling_01.md` (sha256
`cd491a5ff1c1be285803bd1a34667f4094b7aad60cefee2ea44348b6600dbf95`), whose conditions all still bind — including
that **this is the only re-authorisation available to D7 in this round** and that a second abort ends the track
whatever its cause. It changes no threshold, metric, comparator or claim rule, and the expected label recorded
before the first look is untouched.


One note on process, since it bears on how much weight this ruling carries: the review that produced these
findings was commissioned to be adversarial and it was. It found a certain crash on the re-look path, a self-
contradicting results file, a containment clause that swallows protocol refusals, and a published record that can
carry a protected value — none of which the workstream's own passing test suite revealed. That is what the review
was for, and it is why the re-look waits.

