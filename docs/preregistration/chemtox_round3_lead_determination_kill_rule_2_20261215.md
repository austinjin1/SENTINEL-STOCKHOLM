# M4 SENTINEL-Toxin, round 3: lead determination — KILL RULE 2 FIRES, no mechanism claim (2026-12-15)

**Determination: §9 kill rule 2 fires. P1's mechanism claim is dead. Round 3 reports and stops on that claim.**

This is not an interpretation. The trigger is written into the pre-registration in the very words that describe
what happened.

## 1. The registered trigger, verbatim

`docs/preregistration/chemtox_round3_addendum_02.md` §2, stamped, records the prior expectation **before any fit**:

> **Prior expectation, registered now.** The C2 result (`docs/records/chemtox_c2_result_2026-12-07.md`) showed the
> chronic-multitask lever is *negative* on unseen chemistry once clean. A1 is that same form, so **A1 is expected to
> be poor**; if A1 wins, the mechanism is not what is working and **§9 kill rule 2 fires**.

And amendment §9 rule 2: "**A1 within the block MDE of A3** at pool validation → no mechanism claim; report and stop."

The arms, from amendment §4: **A0** drop-censored, "the status quo: discard bound-only rows, as TRIDENT-1 and
Viljanen do verbatim"; **A1** "point targets + endpoint one-hots — the TRIDENT-2 / Wu / R3 form — *is the interval
doing anything?*"; **A3** "proper Tobit (`log_ndtr`) — **the full candidate**".

**A1 won.** Not "came within the MDE of". Won.

## 2. The measurement, made by the lead from the registry

Pool-validation `micro_rmse_exact` (the R5 primary; lower is better), **superseded rows excluded** — 18 of 155
candidate rows carry a supersession and were removed, which is the same 18 that the failed re-review produced. A
first pass that kept them showed A3 at "12 of 8 configs"; that impossibility is what exposed the contamination.

| track · fold | A0 | A1 | A3 (candidate) | A1 − A3 | block MDE |
|---|---|---|---|---|---|
| T7x F0 | 1.191 | **1.223** | 1.431 | **−0.2076** | 0.0480 |
| T7x F1 | 1.343 | **1.311** | 1.627 | **−0.3164** | 0.0480 |
| T7x F2 | 1.350 | **1.299** | 1.556 | **−0.2562** | 0.0480 |
| T8x F0 | 1.109 | **1.103** | 1.203 | **−0.0994** | 0.0491 |
| T8x F1 | 1.191 | **1.158** | 1.265 | **−0.1065** | 0.0491 |
| T8x F2 | 1.283 | **1.209** | 1.368 | **−0.1597** | 0.0491 |

**A1 beats A3 on 6 of 6 cells, by 2.0× to 6.6× the block MDE.** A0 — the status quo that discards bound-only rows —
also beats the candidate on 6 of 6.

**No aggregation choice saves it.** The lead tested every forking path available at this node, denominator 6 cells
each: A1 wins **6 of 6 at best config, 6 of 6 at median, 6 of 6 at mean, and 6 of 6 at worst** — 24 of 24
comparisons. The garden of forking paths has no branch in which the candidate survives.

**The relation cannot reverse as the sweep completes.** A3 is already complete at **8 of 8 configs on all six
cells**; it cannot improve. A1 stands at 8, 8, 8, 5, 4, 4, and since the cell statistic is a minimum over configs,
every further A1 config can only lower A1 and widen the gap. The determination is therefore safe to make now, mid
sweep, and making it now is more honest than making it afterwards.

## 3. Determination

1. **Kill rule 2 fires.** There is **no mechanism claim** for SENTINEL-Toxin round 3. The proper interval-censored
   Tobit likelihood — the thing P1 exists to claim — is **beaten by point targets with endpoint one-hots** on every
   fold of both tracks, and beaten by plain drop-censoring too.
2. **No label.** No STATE OF THE ART and no first-in-class claim for the mechanism, under §4 of tonight's re-issue 03
   ruling or any other route. The MDE arithmetic that occupied the earlier ruling is now moot for this claim: a bar
   is irrelevant to a candidate that loses to its own ablation.
3. **Report and stop, and "report" is the operative half.** This is a **publishable negative result with a
   pre-registered prediction that came true**: a proper censored likelihood does not beat point targets on chronic
   aquatic toxicity at unseen chemistry. The C2 record of 2026-12-07 found the same lever negative on unseen
   chemistry; this is the second independent confirmation, now on a pre-registered design with strict S3 isolation.
   That is worth more than a thin win would have been.
4. **The sweep finishes.** A2, A4 and `trident2_reimpl` still run to completion. "Stop" ends the claim path, not the
   record: the ablation table is what makes the negative result interpretable, and an incomplete table would leave
   the finding unattributable — which is precisely what amendment §4 says ablations exist to prevent. It costs about
   1 GPU-h of a 44 GPU-h cap.
5. **Nothing proceeds to a look on this claim.** No final selection, no seed draw, no FREEZE, no test look for the
   mechanism. The T7x/T8x blocks stay unread. Their realised MDEs 0.0480 and 0.0491 stand on the record as computed
   and are now of historical interest only.
6. **The third independent review of addendum 07 continues**, because the negative result will be reported and a
   reported result needs its code pin reviewed exactly as a claimed one would. A pin is not reviewed less carefully
   because the news is bad.
7. **P(label) 0.20 is resolved as "no label" for the mechanism.** This is the pre-registered 80 % branch, not a
   surprise, and it is recorded as the branch that was always more likely.

## 4. What the lead did and did not choose

**Disclosure.** This determination was written after seeing the numbers — necessarily, since it is a determination
about them. Two things make it safe, and they are stated so a reader can check rather than trust:

- **The trigger was not chosen tonight.** "If A1 wins … §9 kill rule 2 fires" was stamped in addendum 02 §2 **before
  any fit**, together with the reason (the C2 result) and the direction (A1 expected to be poor). The lead's only act
  is to observe that the named condition occurred.
- **A literal reading would have spared the candidate, and the lead did not take it.** Rule 2's own words are "A1
  **within the block MDE** of A3", and here A1 is *outside* the MDE — better by 2× to 6.6×. Read with maximum
  literalism, the rule's condition is unmet and the candidate survives a worse outcome than the one the rule kills it
  for. That reading is absurd, addendum 02 §2 forecloses it, and the lead records that it was available and refused.
  **The reading adopted is the one adverse to the project's own candidate**, which is the only direction in which
  reading a rule after seeing data is safe.

## Lesson

A pre-registered prior expectation is worth more than a pre-registered threshold. The threshold ("within the MDE")
did not describe what happened; the prior expectation ("A1 is expected to be poor; if A1 wins, kill rule 2 fires")
described it exactly, a week before the fits ran. **Register the direction you expect and what you will conclude if
it reverses, not only the number you will compare against** — a threshold can be out-flanked by an outcome nobody
anticipated, and a stated expectation cannot.
