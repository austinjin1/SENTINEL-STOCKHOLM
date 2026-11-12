# SENTINEL-Biota, French track (M5-F) — deviations, written and stamped by the lead

**Written by the lead:** Thu 12 Nov 2026 3:37 AM EST. **Status:** read-only (0444), append-only; a later entry is added by the lead in a new dated block and no entry is ever edited.

**Why this file exists.** `sentinel/models/bioassess/ftestlook.py` refuses every look until this file exists, is
read-only and carries a lead-written registry row of experiment `bioassess_f/deviations` mapping its current
sha256. The module was therefore inert until now. **This file satisfies that gate and nothing else:** the F look
still waits for gate G2, for gate G4, for the French biology pull to finish, and for the lead's explicit go. It
releases no number, no fit and no look.

## 0. Files read, with their sha256 at writing

| File | sha256 |
|---|---|
| `docs/preregistration/bioassess_f_protocol.md` | `480c765fb3f783b2d441f6aaeec6e6d263d42b9ccf15b2515fe23f9ef1ef099e` |
| `docs/preregistration/bioassess_x_protocol.md` | `d5ba296dd1cc6c088212327ee789592b162d0edd8bf6dbab2ece564f33e7d4d1` |
| `docs/preregistration/bioassess_f_comparators.md` | `d6bbfde4d6b6934894bfc7eb0c2d7f7777b234c4d05831c554e003aba72fbe53` |
| `sentinel/models/bioassess/ftestlook.py` | `871f4a7473ac75427714d8cf6aa3e8ab506ab6ca97a5af35f38a98a1dcce1633` |
| `sentinel/events/bioassess_x.py` | `f3129d00ea698e4361561cae9a097abec0cf698b5247001817aa8b1a93954a32` |
| `docs/preregistration/bioassess_x_freeze.json` | `ab4967e2af41d494d1b06929825987beea0485285bde8bb624c222b9ac092dc4` |

## D-1 — the look structure of §12 is superseded by the M5-X v11 structure

Stamped §12 of `bioassess_f_protocol.md` says, byte for byte with whitespace normalised:

```text
- New guard module `ftestlook.py` with the campaign rule-7 hardening, as in M5-X amendment v7–v7b: only the
lead-written FREEZE is accepted; scoring-code hash over the full import closure (including `events.py` and
`fevents.py`); content-hash pins of every data file including the locked store; all artifacts verified before
the claim; `O_EXCL` claim tied to pid/host; access closed at sealing; sealed registry row; rescore refused
once a scoring row exists; BaseException and SIGTERM recorded as aborts; one resume.
```

**The deviation.** `ftestlook.py` is built to the **M5-X protocol v11** look structure, not to the v7–v7b text
that bullet cites. The direction is strictly stricter, and the reason is that v7–v7b is the design its own
independent pre-test review rejected — the single-resume rule named in the last clause above was that reviewer's
principal finding. Building to a cited text in order to honour a citation, when the cited design is the one a
reviewer refused, would be a worse kind of compliance than deviating in the open.

**What changes, and in which direction.** Every guarantee of the §12 list is kept. v11 adds, and this track takes:
four separate commands (claim, chunk, seal, score) instead of one pass; a **label-free prediction phase**, so the
phase that touches the model never sees a label; **write-once units**, so no unit can be silently refitted; chunks
blind to each other; a **pinned read-only code snapshot** that the look verifies against rather than the live
tree; **single-shot scoring**; and verification of the freeze, the snapshot, the data pins and the artefacts at
the start of **every** command rather than once. The single-resume rule of v7–v7b is **replaced**, not relaxed: a
chunk that stops at its time limit is relaunched until every unit exists, a failed unit is recorded and never
written, and the seal refuses while any unit is missing.

- No floor, threshold, endpoint, comparator, family or claim rule of the F protocol changes. This entry is about
  the mechanics of the look only.
- `ftestlook.py` enforces this gate itself (`assert_deviations_stamped`), so the module cannot be used before the
  lead has stamped this file — the workstream wrote its own padlock, which is the right instinct and is recorded
  here as such.

## D-2 — the v11 sentence on event Holm families, read correctly

Protocol v11 of the X track says, at lines 538–539:

```text
Any Holm family formed over listed comparators (events: derived vs each comparator) grows with the
list. No denominator is held at its earlier size.
```

**The reading.** The first sentence does not bite on the event track, because that track does not compare the
derived route against each listed comparator. Its comparators are the two fixed baselines `COMPARATORS =
("rf_geography", "tabpfn_community")` in `sentinel/events/bioassess_x.py:31`, with prevalence and climatology as
references, and `holm(...)` is called in the pinned scorer only for the 12-test confirmatory family. So **no event
family inside the scorer grows with the listed set**, and the first sentence is void as applied to the event
track.

**What remains, and must not be lost with it.** The one genuine event Holm family — v8 item 6, the derived route
against the direct route across the powered events of a block — is applied **post hoc to the sealed `events.json`
p-values in the report**, not inside the pinned scorer, exactly as ruled for the X track in the frozen
`bioassess_x_freeze.json` note (sha256 `ab4967e2af41d494d1b06929825987beea0485285bde8bb624c222b9ac092dc4`, ruling
R-5). The second sentence stays true as a prohibition: no denominator is ever held at an earlier size. The pinned
v11 text is **not edited**; this entry is its correct reading, and the same reading is recorded in the X freeze
note so the two tracks cannot drift apart.

## D-3 — two implementation details that need no new protocol version

- **The R-cap factor.** In the dry run, R-backed methods receive three times the row cap, because the cap as
  written starved `bio.infer`'s R code and the rehearsal could not exercise it. **The cap remains refused outright
  in real mode**, which is the part that matters; this concerns the rehearsal only.
- **Chunk exit code 6.** A unit whose fit raises is recorded, nothing is written for it, the chunk continues, and
  the chunk exits 6 naming it. Before this, one failing unit killed the chunk and every later chunk, so the look
  could never seal — the rehearsal found that and it is fixed. The seal still refuses while any unit is missing,
  so exit 6 cannot become a route to sealing an incomplete look.

Both are implementation detail of v11 items 7 and 2.2 and are recorded here rather than in a new protocol version,
because neither changes a rule, a bound or a claim.

## D-4 — the MEMLM comparator: settings, input form, and a withdrawn argument

MEMLM is run at the **published settings**: 1,000 trees per member (random forest, extremely randomised trees,
LightGBM) and a layer-2 multiple linear regression whose weights come from an internal 5-fold cross-validation
inside each fold's training rows. A 300-tree run may exist only as a **labelled reduced-budget variant** and is
never the comparator. A comparator we cheapened to fit our budget is not the published method, and a win against
it would be a win against something nobody published.

**A withdrawn argument, recorded because it was made.** The workstream initially proposed feeding MEMLM the
track's Hellinger features rather than the paper's raw abundances, on the ground that this is a monotone
per-feature transform and so leaves a threshold-splitting tree ensemble's splits unchanged. **That argument is
wrong and is withdrawn.** The Hellinger value here is the square root of a taxon's share of the sample total
(`sentinel/models/bioassess/fdev.py`), which is a **row-wise closure**: a taxon's value depends on every other
taxon in the same sample, two samples with equal raw counts can order differently, and the fitted trees genuinely
differ. The workstream has a unit test asserting on the real design that the two forms are not interchangeable,
which is the right way to settle it.

- **The ruling.** Both input forms are run on the **first French track and seed**, both measurements are
  registered, and the **stronger** form becomes the comparator of record for every track and seed. Choosing by the
  comparator's own score is the point: it makes the comparator as strong as we can honestly make it, and it looks
  at nothing of ours.
- The choice is registered **before** any paired comparison against a SENTINEL model is computed, so it cannot be
  read as having been made to suit us.
- The form is decided on **French** rows, not on the UK development rows, because deciding a comparator's input
  form on one dataset and applying it to a claim on another could leave us beating an avoidably weakened MEMLM.
- **Why both forms are not simply run everywhere.** The measured cost is about 568 CPU-seconds per cell for raw
  counts and 695 for Hellinger at 20,000 rows; at the protocol's 60,000-row budget and 432 cells per form, both
  forms come to roughly 500 CPU-hours. That is not affordable, and the two cheaper alternatives offered were
  refused: a seed-0-only MEMLM would weaken the comparator's seed coverage exactly where our own claim needs
  per-seed evidence, and extra concurrent CPU jobs for a comparator that is not on the critical path is a resource
  relaxation the lead declined.
- Every write-up states which form was used, the measured figures of both, and that the published paper used raw
  abundances. If the Hellinger form wins, the write-up also says that the comparator was given our candidate's
  feature representation and that this departs from the publication.

## D-5 — how the withdrawn argument was corrected, and why the error stays visible

The wrong monotonicity sentence had been written into `bioassess_f_comparators.md` §9, whose rule B1 says a §9
line is never changed after it is written. The workstream did not rewrite it; it appended a dated line quoting the
wrong sentence, stating plainly that it is wrong and withdrawn, and giving the correct fact with its code
references. It then asked the lead whether to strike the original clause instead.

**The lead declined to strike it.** The append-only rule exists so that nobody can quietly improve the record
after the fact, and that protection is worth more than a file with no visible mistakes in it. So the wrong
sentence survives inside the immutable earlier line, one line above its withdrawal, and a reader who finds the
error also finds that we found it. The working handoff was corrected in place, for the opposite reason: its job is
to stop a downstream reader picking up a false claim.

## What this file does not do

- It stamps no protocol, releases no fit, no number and no look, and changes no floor, threshold, endpoint,
  comparator, family or claim rule.
- The F look still waits for gate G2, gate G4, the French biology pull and the lead's explicit go.
- Where this file and a lead message differ, this file wins. A correction is a new dated entry appended by the
  lead, never an edit.
