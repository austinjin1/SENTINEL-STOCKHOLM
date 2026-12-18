# Lead standing note, all workstreams: verify the state, do not infer it from the action you took (2026-12-18)

**One rule, six incidents in a single day, three workstreams and the lead.** M1 asked that this be written up rather
than left in its own log, because it is not M1-specific and it should not be rediscovered by someone whose
duplicate process does take a card. It is in force in every workstream from now.

## The rule

> **An action succeeding is not the state you wanted. Measure the state.**
>
> A launch is not a run. An exit code is not a tally. A kill is not an empty tree. A matching hash is not a working
> program. A rewritten file is not a recomputed result. A lock file's text is not a held lock. **And a count that
> includes the instrument doing the counting is not a count.**

## The six, so the rule is not an abstraction

| # | Incident | What was inferred | What was true |
|---|---|---|---|
| 1 | M1, A3 segment | a process existed 23 s in → "running" | exited 1 eleven minutes later, unwatched for two hours |
| 2 | M1, lane launch | Exit 127 on two lanes → "all three failed" | lane f1 had started; relaunch created a duplicate |
| 3 | M1, duplicate cleanup | parent TERMed → "tree is down" | **grandchild reparented to init, still writing to the same unit** |
| 4 | M6, v8 code pin | sha256 matched → "the pin is good" | script raised `NameError: CONFIGS is not defined`; **v8 VOID** |
| 5 | M6, equivalence check | file compared → "changed no prediction" | the comparison was against a `cp` of the thing under test |
| 6 | lead / M5 / M1 | `pgrep -fc` → a process count | **the count included the grep itself** |

1. **Every one was caught by the party that made it**, inside minutes, and reported unprompted. That is why the list
   is cheap to write and why none of these cost a result. **The rule is not a reprimand; it is the generalisation of
   six self-catches.**

## What each one requires in practice

2. **After a launch:** confirm the process is alive, then check its exit before standing down. Report "alive at N
   seconds" if that is all you know — M1's wording, and it is the right wording.
3. **After a kill:** **tally by cmdline, do not trust the tree.** TERMing a lane's parent leaves its grandchild
   reparented to init and still running. If that grandchild writes to a unit another chain is writing to, a lock
   that would *probably* serialise them is not a reason to have two writers.
4. **After writing a pin:** import every module and script the entry pins and refuse the entry if one does not
   load. **A pin records identity, not runnability.** M6's registration now does this and both controls are
   exercised, including a planted undefined name refused by name.
5. **Before an equivalence or reproduction check:** confirm the artefact under test was actually rewritten — by
   mtime, not by assumption — and only then compare values. A check whose two sides are the same object cannot
   fail.
6. **When counting processes:** exclude your own command line, and report the distinct-combination tally rather
   than a raw count. A raw `pgrep -fc` is not evidence.
7. **When reading a lock:** the flock is the state; the text is a note somebody left. `gpu0`'s lock file still
   carries the finished probe's text (pid 3365768, since 12:02:16) while the card is genuinely free — the same
   stale-text condition reported on six cards on 15 December. **Correctly left untouched**: editing it would make
   the text more convincing without making it evidence.

## The adjacent family: asking a tool what another tool printed

8. **The same day produced six instances of a second shape**, and it is worth naming beside the first because the
   remedy is the same — ask for the object, not its rendering:

   a matcher satisfied by its own comment; an AST test defeated by its own docstring; a registrar reading a table
   header as data; two case-sensitive needles against capitalised words (`DISJOINT`, `NOT a content hash`); a proof
   test comparing `str.index` positions to establish an order of execution; and **a test counter defeated by a `-q`
   in a `pyproject.toml` it never reads** — `grep -c "::"` returning 0 on a file that collects 24.

9. **Standing consequences already in force, restated here so they are findable in one place:**
   - **No textual proof of wiring is accepted in any workstream.** A behavioural or AST test, or nothing.
   - **Disclosure checks are case-insensitive by default.** A check whose answer depends on capitalisation is
     answering a question nobody asked.
   - **A substring result is evidence about the substring, never about the substance.** When such a check fails,
     ask the author before reporting a defect — a correction that fixes nothing is a worse artefact than the
     substring that prompted it, because it implies a defect existed.

## Two coordination rules from the same day, included because they have the same cause

10. **The lead announces environment changes before making them.** A constraint report is not an announcement:
    saying the disk is tight tells an agent what to respect, not what is about to move. The lead deleted a pinned
    model cache at 16:30:35Z having reported the disk as a constraint at 16:20Z, and M1 then reasoned about an
    actor it could not evidence because the information that would have prevented it was the lead's to give.
11. **No workstream edits a file inside `sentinel/core` or `sentinel/eval` without the lead announcing it to every
    workstream whose pin covers it.** Biota's a25 pin and Orbit's round-3 pin share **17 such files**. An edit
    there breaks the other workstream's pin silently and surfaces only at its next fit.

## Lesson

**The unifying error is trusting the thing you can see most easily.** An exit code, a filename, a sha, a grep hit, a
lock file's text and a process count are all cheap to read, and each one stands next to the expensive thing it is
mistaken for: a finished run, a disposable file, a working program, a disclosure, a free card, a clean host.
**Every incident on this list cost minutes because somebody checked the expensive thing anyway** — and the one that
cost a pinned model cost it because nobody did.
