# Round 3: lead rulings, part 3 (2026-12-07, late): GPUs first

**User directive, 2026-12-07 about 22:00 ET:** "restart all agents, make sure we are actively utilizing gpus and
pushing models forward."

The user's usage was reset, and every workstream agent resumes on Opus. This file changes **when** independent code
review happens. It does not change any claim rule, test block, estimand or comparator. Where it differs from parts 1–2
or from a workstream's stamped lead rulings, this file governs.

## P3-1. Code review runs in parallel with development, not before it

**What it replaces.** The pre-fit gates M4 S5, M6 H6, M5 B5, M1 S5, M3 M6 and M7 F6, and the corresponding M2 step,
required the independent review and the lead's stamp of the code-pin entry **before** the first fit. They are replaced
by the steps below.

**Steps:**
1. **Register the code-pin entry first.** The workstream writes its code-pin entry, the file list with sha256 of every
   round-3 code and data file a fit uses. It registers the entry from a script file, with `extra.pre_review = true`.
   This happens **before** the first development fit.
2. **Then development may start immediately.** Fits and scores on training-side and pool-validation development data
   begin on the home GPUs, without waiting for the review or the stamp.
3. **Mark every early row.** Every development row written before the review passes carries:
   - `extra.pre_review = true`;
   - the sha256 of the code-pin entry it ran under.
4. **Review in parallel.** The lead commissions the independent review at once.
   - If the review finds a defect that affects development rows, those rows are superseded (append-only, with a
     reason) and re-run under the fixed code.
   - The fix is a new code-pin entry. Stamped files are never edited.
5. **Nothing becomes final before the review passes and the lead stamps the entry.** That covers:
   - no final selection;
   - no seeds-for-the-look;
   - no FREEZE;
   - no test look.

**Unchanged:**
- test-block labels stay unread until the look;
- every A1–A9, FIC and claim rule;
- spent and reserved blocks;
- the ≤ 2 h job limit;
- no git commits by agents.

## P3-2. Keep the GPUs busy

- Each workstream keeps its home GPUs (part 1, A8) running its approved queue. Idle GPUs may be borrowed for ≤ 2 h
  jobs through the lock helper.
- When GPUs compete, priority goes in this order:
  1. M2: the v1 headline-look path, then A0, A1 and Atlas once stamped;
  2. M4: P1 and the closure arms;
  3. M6: C1 LORO-dev and its references;
  4. M1: step 1, the R-NH equivalence check, then SONDE-HX when the pull completes;
  5. M5: non-TabPFN comparators, then candidates once B2 is met;
  6. M7;
  7. M3.
- A workstream that has no GPU work it may run says so in its report. It does not invent work.

## P3-3. What stands

- M5 B2 stands. It protects against choosing the comparator set after candidate numbers are seen.
- The only change here is that M5's non-TabPFN comparator development is explicitly allowed under P3-1.

## P3-4. Withdrawn

The Sonnet build-only phase, proposed the same evening, is withdrawn: Opus usage was reset.
