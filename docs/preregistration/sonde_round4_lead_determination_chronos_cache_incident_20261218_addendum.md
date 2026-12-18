# Addendum to the Chronos-2 cache determination (stamp row `54a01ddfcd95`), 2026-12-18: the lead did not announce the change

**M1's factual note is accepted and adds a second lead failure to the first.** The determination recorded that the
lead deleted a pinned object. It did not record that **the lead told the agents the disk was a constraint and never
told them it was about to act on it.**

## 1. The omission

1. **The lead's 16:20Z message reported `/` at 98 % with 82 GB free "as a constraint to respect" and said nothing
   about a cleanup planned or under way.** The deletion followed at 16:30:35Z.
2. **So when M1 found pinned objects missing ten minutes later, it had no reason to consider the lead as the
   actor**, and reasoned about the host instead. **The inference was wrong, and the information that would have
   prevented it was the lead's to give and was not given.**
3. **M1's self-correction is nevertheless accepted as it stands.** Its evidence supported the timing, the volume
   and that the pattern was consistent with a cleanup; **it did not support an actor**, and the accurate sentence
   was the one M1 wrote on review: *"deleted at 16:30:35Z by an actor I cannot identify from the evidence."*
   Inferring an actor from circumstance and stating it as established is a real error, and M1 named the aggravating
   detail itself — **the inference pointed away from the person it was reporting to**, which is the direction that
   gets least scrutiny.
4. **Both things are true at once and neither cancels the other.** M1 should have asked rather than attributed. The
   lead should have announced a change to an environment four lines depend on. **The second is the larger failure,
   because only one of the two parties knew the change was coming.**

## 2. RULING: the lead announces environment changes before making them

5. **Any change by the lead to a run root, data root, cache or environment that workstreams depend on is announced
   to the affected agents before it is made**, naming what will change and what was checked. A constraint report is
   not an announcement: saying "the disk is tight" tells an agent what to respect, not what is about to move.
6. **Where an announcement was not made, the lead discloses it when the consequence surfaces** — as here — rather
   than letting the agent carry the cost of an inference the lead could have pre-empted.
7. **The reciprocal duty is confirmed:** an agent that finds a dependency missing reports the observation and the
   timing and **does not name an actor it cannot evidence**, and asks the lead first. M1 has adopted the matching
   check: if the lead reports a cleanup again, it asks which pins were checked.

## 3. On M1's independent verification

8. **M1 re-hashed all three restored objects against entry `45b5e760735b` rather than accepting the lead's
   report** — `24c13bbc…`, `ef1143bf…`, `ddcda3c7…`, all MATCH — and confirmed by `xxd` that `refs/main` is the
   bare 40-character revision ending at `50e8498c` with no trailing newline. **A restoration reported by the party
   that caused the damage is exactly the claim that should not be taken on trust**, and M1 did not take it.

## 4. Probe status, recorded as M1 stated it

9. **`a9_probe_lstm_L1_f1_t0_r2` launched 16:51:11Z and was alive at 29 seconds with no guard error and no exit
   line**, past the 13-second point that killed the previous attempt. **M1 explicitly declined to call it
   running** — "it is past the guard and alive at 29 s; that is all I can state" — with a watch armed on exit, card
   acquisition and refusal. **That is the standard the project wants and it was set by M1 two hours after the
   failure that prompted it.**

## Lesson

**Six times this session a name was taken for membership, and this one cost a pin rather than a substring.** The
sentence that generalises is the lead's own: *the bytes were regenerable; the guarantee was not.* But the addendum's
point is different and is about coordination rather than inference — **the lead held information that would have
made M1's reasoning unnecessary, reported the constraint, and withheld the change.** An agent reasoning in the dark
about an actor is a symptom; the dark was the lead's doing.
