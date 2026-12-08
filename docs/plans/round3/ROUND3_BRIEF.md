# Round 3: novel SOTA models first (lead brief, 2026-12-07)

**User directive, 2026-12-07:** "keep proceeding with the project, i need you to review the plan and keep innovating
towards novel models first that are all sota".

These earlier directives still stand:
- 2026-11-09: "all individual models must be SOTA, … harder tasks, more data";
- 2026-11-10: "deep research into these architectures … build novel architectures … if simple ML is doing the best
  the task needs to be harder";
- 2026-11-10: "make no mistakes".

## Scope and priority

1. **First:** the seven modality models, M1–M7 (display names and code keys are in `docs/NAMES.md`).
2. **Paused** until the lead lifts the pause: SENTINEL-Fuse, SENTINEL-Sim and causal work, the AEGIS downstream apps,
   the Console, and the EW-v2 live trial (on the user's hold since 2026-11-10).

## What counts as SOTA (unchanged)

The definitions in `RESEARCH_PLAN.md` §15.1 and §15.5 (amendments) and rules 1–8 of `docs/plans/sota_campaign.md`
are unchanged. A **novel SENTINEL model** earns a label only when all of the following hold:
- The test is a single look at an **unseen, pre-registered, frozen** test block.
- Results hold over at least 3 seeds.
- The paired block-bootstrap 95% CI excludes 0 against both:
  - the strongest published method, re-run on our split where code exists;
  - the strongest simple baseline, including a tuned GBM given the same inputs and data.
- Holm correction is applied across the family.

The label is scoped to its track. Two further conditions:
- **Ensembles** are credited to SENTINEL only next to a matched, baseline-only ensemble control (X8).
- **"Novel"** means the design is ours and differs from published methods. Record a dated novelty check in
  `docs/novelty_checks/`.

The round-v2 synthesis (`docs/plans/architecture_research/SYNTHESIS.md`) found that simple ML ties because of
**information and test power, not capacity**. Treat that as the hypothesis to beat: either bring information or
inductive bias a GBM cannot use, or don't propose it.

## Phase 1 (now): plan review and round-3 proposal, with no model fits

Write a **new** file, `docs/plans/round3/<M#>_round3_plan.md`, with these sections:

1. **Where the model stands.** Include registry ids for every item:
   - every test look and label so far;
   - the best val/CV numbers on live tracks, against the bar;
   - spent blocks;
   - reserved unseen blocks still available, with their counts and power.
2. **What round v2 tried and what it showed.** For each arm, give the outcome, its registry id, and what it says about
   information versus capacity.
3. **Open defects** from `REVIEW_REPORT_CODEBASE_2026-11-24.md` that touch this model, with a fix plan. These go
   first in phase 2. Cover:
   - data-layer bugs;
   - leaks;
   - unstamped protocols;
   - failing guards;
   - unreported results.
4. **Literature check, dated 2026-12-07.** Use WebSearch/WebFetch if you have them; if you do not, say so and use
   `docs/research/` plus the existing novelty checks. Cover:
   - the current strongest published method(s) for the exact task and metric (2024–2026), with links;
   - their reported numbers;
   - whether code exists to re-run them on our split.
5. **Diagnosis.** Why the model is not SOTA now: information, inductive bias, data size or test power. Back it with
   evidence.
6. **Proposals.** Give 2–4 novel model candidates, ranked by expected P(scoped label) per GPU-hour. For each:
   - the architecture: what is new, the falsifiable claim about what it carries that a GBM lacks, and the ablation
     that switches the novelty off;
   - the data, sized within the disk cap;
   - the unseen test block: an existing reservation, or a new one defined a priori. Give a power or MDE estimate from
     counts only;
   - the comparators: published, simple, and the matched ensemble control;
   - the config cap, GPU-h, CPU-h and wall-clock ETA;
   - the kill criteria;
   - P(label), with reasoning.

   Prefer more data and harder, unseen tracks over bigger networks. Also say which pending round-v2 arms to continue
   or kill, and why.
7. **Needs.** Decisions you need from the lead or the user: downloads, licences, shared-code changes.

Then return a summary of 400 words or fewer to the lead covering:
- status in one line;
- the top proposal;
- the test block and its power;
- P(label);
- GPU-h;
- blockers.

**Phase-1 limits:**
- Read anything.
- You may run read-only inventory scripts (row, site and date counts) for power checks.
- Do **not**:
  - fit any model, or compute any validation metric on a new arm;
  - read label values in reserved or unseen test blocks (counts only);
  - write to the registry;
  - download anything over 1 GB;
  - edit existing files.
- Write only your new plan file.

## Phase 2 (after the lead's rulings)

The lead answers each proposal with an explicit go or no-go and a GPU allocation. Each go then follows the usual
cycle:
1. One round-3 amendment per workstream, `docs/preregistration/<code key>_round3_amendment.md`, written before any
   validation number on a new arm.
2. The lead stamps it.
3. Validation/CV work.
4. Freeze.
5. A single test look, authorised by the lead.

## Standing rules (read the sources; this is a summary)

**Integrity:**
- `RESEARCH_PLAN.md` §3, §14 and §15; `docs/CONTRIBUTING_V2.md`; `docs/plans/sota_campaign.md`; and the rulings for
  your model in `docs/plans/architecture_research/LEAD_DECISIONS_20261110.md`.

**Numbers and provenance (fixes for review W3/W4):**
- Every reported number goes through `sentinel.core.registry.log_result` from a script file under `scripts/` or
  `sentinel/`. Never use `python -c` or stdin.
- Every training or evaluation run is wrapped in `sentinel.core.runlog.TrainingRun`.
- Never edit `results/registry.jsonl` by hand.

**Frozen files:**
- Never edit FREEZE records, `*_lock.json`, `*_lead_rulings.md`, stamped amendments or protocols, sha-pinned files,
  or anything chmod 0444. Changes go in new files.
- Spent test blocks are never reused. Reserved blocks are never trained or tuned on, by any workstream.

**Compute:**
- Use the conda env `sentinel2` (`/home/bcheng/miniconda3/envs/sentinel2/bin/python`), always with `-B`.
- Take GPUs only through the `sentinel/core/gpu.py` lock helper, with `--min-free-mb`. The cap file allows 0,1,3–9.
- Never use a GPU with another user's process on it.
- Keep each job to 2 h or less: checkpoint and chunk.
- Use at most 6 CPU threads per job (OMP/MKL/torch).

**Disk:**
- Run `df -h /home/bcheng` before any download or build. Stop if free space would drop below 60 GB.
- Per-workstream caps are in `sota_campaign.md`.

**Boundaries:**
- No git commits or pushes.
- Never read `~/.config/sentinel/keys.env`; library code loads the keys.
- Don't edit other workstreams' files.
- Shared code (`sentinel/core`, `sentinel/eval`, shared loaders in `sentinel/data`) changes only with a lead OK.

**Honesty:** report negatives, failures and anything that looks too good as plainly as wins.
