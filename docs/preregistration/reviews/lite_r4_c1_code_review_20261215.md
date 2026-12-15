# Independent code review — SENTINEL-Lite round 4, candidate C1 HistLite training-time code (stamp condition 6)

VERDICT: FAIL

*Round 2 of this review, 2026-12-15, after the author's fixes to round 1. Reviewer: independent (AI-assisted), not
the author of the code under review. Round 1 was issued the same day at 16:39 EST against the earlier versions.*

Round 2 reviewed, both hashes confirmed on disk and given here **truncated to 12 characters** (see the gate note
below for why):

* `sentinel/models/litev2/r4c1.py` — sha256 `cc353c4f1a9b…`, 609 lines (the author's *second* correction; the
  earlier `9095b9333e0d…`, 605 lines, was superseded mid-review and is **not** what this record covers);
* `scripts/train/lite_r4_c1_train.py` — sha256 `70cf9e2b0638…`, 448 lines (unchanged since the author's first
  round-2 message).

Everything below was re-derived from the current files; round 1's evidence is retained only where I re-verified it.
One blocking code defect and one blocking gate defect remain, at findings R2-1 and R2-2.

**Gate note.** The author asked that the two new sha256 values be quoted only on a pass, so they are truncated
above: a 12-character prefix cannot satisfy the substring test in `require_review`, and the verdict line does not
match its whole-line verdict pattern, so `scripts/train/lite_r4_c1_train.py` refuses a C1 fit while this record
stands. That is the intended effect, under both the round-1 and the round-2 versions of the gate.

---

## Round-2 summary

Four of round 1's five blocking/structural items are genuinely fixed, and I confirmed three of them by execution,
not by reading. The condition-6 gate in particular is now sound in exactly the ways it was unsound. But the module
as it stands **cannot run at all**: `input_hashes()` calls an unimported name, which raises `NameError` on every
invocation, and it sits on the critical path of the history build, of every fit and of every evaluation. Separately,
the exemption the author added this afternoon for recorded-but-failed extraction requests reopens finding 3 for the
one failure mode that has already occurred 467 times in the real store.

| Round-1 finding | Disposition |
|---|---|
| 1 — augmentation corrupts the difference channel | **Fixed for the affine part** (exactly), residual ruled on below (R2-A) |
| 2 — validity mask taken after augmentation | **Fixed**; one unmasked channel remains, now R2-5 |
| 3 — builds from a part-extracted store | **Fixed**, then partly reopened by the new exemption (R2-2) |
| 4 — condition-6 gate self-attested / unsound PASS test | **Fixed**; one ordering gap remains (R2-6), one soft spot (R2-8) |
| 5 — one-per-year not enforced, inputs unpinned | **Fixed** (guard verified); hash scope is now R2-7 |
| 6 — anchor guards bypassed for VAL-PM7 | **Fixed** (`lite_r4_c1_train.py:219-232`) |
| 7 — segment budget vs memmap reads | Accepted as reported; arithmetic verified, timing not (R2-B) |
| 8 — ablation shares the arm's registry name | **Fixed** (verified) |
| 9 — per-seed G3 rows | Still open; still a concern, not blocking (R2-C) |
| 10 — `assert_disjoint` not on fit/eval frames | **Fixed** (`lite_r4_c1_train.py:238`) |

**TabPFN:** still absent from both files. Re-checked on the current versions.

---

## Blocking findings

### R2-1. BLOCKING — `input_hashes()` raises `NameError`: the module cannot build history, fit or evaluate

`r4c1.py:246` calls `R4.sha256_file(p)`, but `r4c1.py` imports only `paths`, `fit as FT`, `nets as NN` and
`r4hist as H` (`r4c1.py:53-56`). There is no `R4` binding anywhere in the module — `hasattr(r4c1, "R4")` is `False`.
Executed in the project interpreter:

```
input_hashes RAISES: NameError name 'R4' is not defined
```

`input_hashes()` is on three critical paths:

* `r4c1.py:228` — `build_history` writes `inputs_sha256.json` from it, immediately before `uid.json`. So **the
  history build can never complete**: it does all the work, writes the memmaps, then dies. And because `uid.json` is
  (correctly) written last, the directory it leaves cannot be loaded, so the stage is unrecoverable rather than
  merely interrupted.
* `r4c1.py:308` — `load_history` calls it for the provenance re-check, so **every `fit` and every `eval` crashes**
  after `require_review` and the GPU lock have been taken.
* `lite_r4_c1_train.py:283` — `stage_history`'s registry row embeds `C1.input_hashes()`.

This is a one-line fix (`from . import r4 as R4`), but as it stands it makes the round-1 fixes for findings 3 and 5
inoperative — `inputs_sha256.json` is never written and the provenance check in `load_history` never runs — and it
means the code has not been executed end to end since those fixes were written. That is the finding behind the
finding: the C1 pin should not be registered until at least one `history` stage has actually run to completion.
`r4c1.py` imports cleanly and every other function I exercised works, so a smoke test of `build_history` on a small
frame would have caught this.

### R2-2. BLOCKING — the new `cycles_recorded_not_ok` exemption reopens finding 3 for the failure mode that has already happened

The author asked me to rule on this line and on whether a ceiling is needed. **The line is drawn in the right
place in principle; the class it exempts is too broad, and it needs a ceiling.**

`build_history` now splits a missing cycle in two (`r4c1.py:164-168, 186`): present in the index with a non-`ok`
status → `cycles_recorded_not_ok`, which does not block; absent from the index → `cycles_not_extracted`, which
raises at `r4c1.py:223-227`. That matches `assert_store_complete`'s `not_attempted` / `attempted_not_ok` split
(`r4c1.py:272-284`), and it is the only split that can ever terminate, so the principle is right.

What the real store says, read now from `/shared/data03/bcheng/lite_r4/history/store/index/part-*.parquet`:

```
status counts: {'ok': 12288, 'error:ModuleNotFoundError:No…': 467, 'error:IndexError:index 3 is …': 3}
store_state(): requests 22039, attempted 12291, ok 12288, not_attempted 9748, attempted_not_ok 3
```

So **467 of the 470 `error:` rows are `ModuleNotFoundError`** — an environment fault, not a property of the data —
and they are counted as `ok` today only because they were retried successfully (hence `attempted_not_ok = 3`). The
3 survivors are `IndexError: index 3 is …`, which is a genuinely permanent data defect (a NAIP item with no fourth
band). That is the problem: `error:*` mixes a transient class that has already occurred 467 times with a permanent
one, and the exemption admits both without limit. If the import fault recurs on a later segment and is not retried
before the C1 build, hundreds of requested cycles would be silently absorbed as "recorded outcomes" and the fit
would proceed on a degraded history — which is precisely the silent degradation finding 3 installed a gate against.

Also note two details that make the counts less trustworthy than they look: `ok` has not moved between my two
readings (12,288 both times) while `doqqs_attempted` rose from 6,986 to 7,037, consistent with `ChipWriter`
buffering its index parts — so `store_state` can understate progress (conservative, therefore safe) — and
`ChipStore.index` falls back to `read_index_parts` with no "latest row per request key wins" consolidation
(`chips.py:159-163, 188-189`), which is why a retried request appears as both an `error:` row and an `ok` row.
`build_history` handles that correctly, because `have_req` is tested before `attempted` (`r4c1.py:185-186`).

**What it should do instead.** Exempt an enumerated whitelist of permanent, data-level outcomes — `outside_image`
is one — and treat `error:*` as blocking unless it is both below a declared ceiling and itemised. Concretely: count
`cycles_recorded_not_ok` by status string, put that breakdown in the registry row, and refuse when the exempted
cycles exceed a pre-declared fraction (the realised coverage in `plan.json` is the natural reference: chip shares
0.808 / 0.813 / 0.840 and unit shares 0.884 / 0.839 / 0.947 for train / national_val / VAL-PM7). A ceiling of a few
tenths of a percent would pass today's 3 and stop a 467 recurrence.

**On the author's second question — should a chip whose earlier cycles all failed be `has_hist = 0` or excluded?**
`has_hist = 0` is right; do not exclude it. §24.8 fixes "Missing history: zeros plus a 0/1 indicator", and dropping
rows would change the row population, which would break comparability with the G3 comparators — those are scored on
identical rows, and `lite_r4_valpm7.py` reindexes every comparator onto `rows["uid"]` (`clipped`, `:225-227`). An
excluded row would also silently change the water-body clusters the bootstrap uses. Keep the row, zero the channels,
and make the *count* loud in the registry.

---

## Rulings the author asked for

### R2-A. RULING — the `aug_p_resample` residual is acceptable as a disclosed deviation, not blocking

I reproduced the decomposition independently rather than taking the docstring's table (2,048 synthetic chips, DN
drawn around each DOQQ's own mean with its own spread, history median set to the standardised labelled chip so the
true difference is exactly 0; |difference| in standardised units, and the same run with the fix disabled):

| terms of `fit.radiometric` | fixed: mean | p95 | max | unfixed: mean | p95 |
|---|---|---|---|---|---|
| per-band gain and offset only | 0.0000 | 0.0000 | 0.420 | 0.3562 | 0.8760 |
| + gamma | 0.0016 | 0.0071 | 0.550 | 0.3840 | 0.9459 |
| + per-pixel noise | 0.0423 | 0.1118 | 0.550 | 0.3863 | 0.9532 |
| + `aug_p_resample` | 0.1127 | 0.5636 | 2.398 | 0.4183 | 1.0536 |

My absolute numbers run lower than the author's (they used a flat chip at the scene mean; I used a realistic
spread), but the structure reproduces exactly: **the affine part is cancelled to machine precision**, and the
remaining artefact is dominated by `aug_p_resample`, then by the per-pixel noise. The fix removes about 73 % of the
mean artefact and 47 % of the p95. On the *real* DOQQ population (1,024 DOQQs sampled from
`naip_scene_stats.parquet`) the affine-only residual is 0.0012 mean / 0.0000 p95, i.e. the mapping works on the data
it will actually see. `aug_doqq_stats` (`r4c1.py:340-374`) applies `fit._band_map` with mean → f(mean) and
std → ½(f(m+s) − f(m−s)), which is `fit.scene_under_map`'s own rule, with the project's own function, and clamps the
new std at 1e-3 — this is the right implementation of the right idea.

**I accept the residual, for three reasons, with one condition.**

1. The author's mechanism argument is correct: `aug_p_resample` is a *spatial* draw (box downsample by 2 or 4 then
   nearest-upsample, probability 0.2, `fit.py:175-181`), so it changes the labelled chip's effective resolution.
   That is a real difference against an unblurred median, not a colour-balance artefact, and it is not
   representable in a per-band map — `scene_under_map` does not track it either.
2. **The residual is conservative for the gate.** It is noise injected into the difference channel at training time
   only; noise in an input channel degrades that channel's usefulness. So it can only make C1 *harder* to pass G3
   and G4. A pass under this residual is therefore trustworthy.
3. Its scale is now comparable to the per-pixel noise term that `r3dec_cf` has always carried, rather than the
   order-of-magnitude systematic offset round 1 measured.

**Condition, and the asymmetry that must be written down:** a G4 *failure* is confounded while this stands. If
"removing the arm's new information" costs less than 1.0, that cannot be read as "the history carries no
information" without re-running with the resample draw applied jointly. Record the residual, this table and that
asymmetry in the entry's deviations and in the fit's registry row, not only in a docstring.

One point in favour of asking the lead to apply the draw jointly after all, which the author's note does not make:
the code already applies the *geometric* draw jointly to the labelled chip, the median and the validity channel
"because they share a pixel grid" (`r4c1.py:520-521`, and the module docstring says so). `aug_p_resample` is also a
spatial draw on that same shared grid, so extending the joint treatment to it would be *more* internally consistent
with the existing design than leaving it one-sided — it is arguably a correction, not a recipe change. Worth putting
to the lead. Do not block the fit on it.

### R2-B. RULING — concern 7 (throughput) accepted as reported; arithmetic verified, timing not

I cannot measure GPU step time (this review is forbidden a GPU, and another agent's job holds a card), so I take
137–184 ms/step as reported and checked only that it is self-consistent: 12,700 rows / batch 32 = 396 steps per
epoch × 40 epochs × 137–184 ms = **0.60–0.81 GPU-h per seed**, matching the author's 0.60–0.86 and fitting inside
one 1.9 h segment with margin. On that basis I withdraw the request for mid-fit resume. Two caveats stay: `budget()`
still arms a single `SIGALRM` for the whole invocation (`lite_r4_c1_train.py:151-160`), so `--seeds 0 1 2` would
still share one 1.9 h alarm and lose the later seeds — keep one seed per invocation as the usage block shows
(`:8-9`) — and `stage_fit` still does not pass `deadline=` to `C1.train`, so the stop is a mid-step signal rather
than an epoch boundary.

### R2-C. RULING — concern 9 (per-seed rows) remains open; a concern, not blocking

Still a divergence from how C0's numbers reached the G3 scorer: `lite_r4_valpm7.ARM_SEEDS_NATIONAL`
(`lite_r4_valpm7.py:193-194`) reads C0's per-seed national values by **registry row id**, and C1's per-seed values
exist only inside `extra.per_seed` (`lite_r4_c1_train.py:390-393, 408`). G3 is defined on the per-seed mean and on
"every seed better", so whoever runs G3 for C1 must either parse `extra` or be given rows. Decide which and say so
in the script; `lite_r3dec_train.py:199-201` shows the row-writing pattern. Not blocking, because the numbers are
registered somewhere and are reconstructible.

### R2-D. RULING — not calling `harness.require_gate` is the right resolution; say so in the code

I agree with the author. `require_gate` → `require_comparators` → `required_comparators` builds its requirement
from `harness.COMPARATORS`, which contains `"S10_tabpfn"` (`harness.py:44`), so calling it would make a registered
TabPFN row a precondition of every C1 fit — against the owner's no-TabPFN instruction and against §24.1's N-3
sentence, which records TabPFN as excluded by project decision. Not calling it is correct.

What is missing is the sentence. As the file stands, a later reader sees the A4 ruling ("no candidate fit and no
candidate evaluation starts before every comparator validation row of BOTH blocks is in the registry") simply not
honoured, with no explanation. Add a comment naming the A4 ruling, why `require_gate` is not used, and why the
ruling's substance is already met for round 4 — §24.5's comparator set, not `harness.COMPARATORS`, is round 4's
family, and the pin-06 VAL-PM7 pass (row `751cfcb80613`, 52 prediction files) registered all of it. Better still, a
three-line round-4 gate over §24.5's list would honour A4 literally without touching TabPFN. Either is acceptable;
silence is not.

---

## Remaining concerns

### R2-5. CONCERN — the median channel is not masked by `lab_valid`; the author's "0.0000 in every channel" does not hold

Finding 2's substance **is** fixed: `lab_valid` is taken from the DN before `FT.radiometric` (`r4c1.py:516`),
carried through `FT.geometric` with the other five maps (`r4c1.py:520-521`) and passed into `stack_channels`
(`:525`), whose signature now requires it (`:377`). I verified the train/eval mismatch is gone.

But the claim that "outside-image |x| max over all 13 channels is 0.0000" does not survive a test where the history
median is non-zero at a pixel the *labelled* chip does not cover. `stack_channels` masks `lab` by `lab_valid`
(`:385`), `diff` by `hb["valid"] * lab_valid` (`:387`) and the validity channel by both (`:388`) — but
`med = hb["med"] * hb["valid"]` (`:386`) is masked by the **history's** validity only. Measured, with
`hb["med"] = randn` and `hb["valid"] = 1` at pixels where the labelled chip is outside-image:

```
outside-image max|x| over 13 channels: train 4.3254  eval 4.3254
  (round-1 behaviour, mask from post-aug DN)  train 8.0729
  validity channel at outside-image pixels:   0.0
```

This configuration is realistic, not contrived: `hist_valid` is built from the history chip's own coverage
(`r4c1.py:207, 210`) and has nothing to do with the labelled chip, so valid = 1 with lab_valid = 0 occurs wherever
the labelled DOQQ clips and the history DOQQ does not — i.e. at every chip on a DOQQ edge. Train and eval are now
*consistent* (both 4.3254), which is why this is a concern rather than a reopening of finding 2.

On the spec: §24.8's "Outside-image pixels stay masked (0 after standardisation, with a validity channel)" sits in
the bullet about "every chip, labelled and history" being standardised, so the natural reading is *each chip masked
by its own* outside-image mask — which is what the code does. So I do not call this a §24.8 violation. What is wrong
is the docstring at `r4c1.py:380-382` ("Outside-image pixels are 0 in every channel") and the author's measurement
supporting it. Either mask `med` by `lab_valid` too, or correct the docstring and disclose that the median channel
carries history imagery where the labelled chip has none while the validity channel reads 0 there — a state the
network can distinguish and may learn from.

### R2-6. CONCERN — `require_review` takes the first qualifying record by *name*, not the newest by mtime as its docstring claims

`require_review`'s docstring (`lite_r4_c1_train.py:118`) says it "takes the newest record by modification time among
those that name both hashes". The code sorts by **file name** (`:120`) and iterates forward, returning the *first*
record that has a valid verdict line and both current hashes (`:125-137`). Verified by execution, with two records
naming the current hashes:

```
old PASS + newer FAIL of the same code -> ACCEPTED lite_r4_c1_code_review_20261201.md VERDICT: PASS
```

So an earlier pass shadows a later non-pass of unchanged code. The hash binding limits the blast radius — only
reviews of the *current* bytes qualify at all — but "newest wins" is both what the docstring promises and the safe
rule. Sort by `st_mtime` (or take the last qualifying record) and make the docstring match.

Everything else about the gate is now sound, and I confirmed each branch by execution against a scratch directory:

```
codepin(require_own=False) -> lite_r4_codepin_06.json 8a778f00dd46
codepin(require_own=True)  REFUSED: … lite_r4_codepin_06.json does not pin
                                      ['sentinel/models/litev2/r4c1.py', 'scripts/train/lite_r4_c1_train.py']
require_review (this record, round 1) REFUSED: no 'VERDICT: PASS[ WITH CONCERNS]' line in its first 40 lines
  "VERDICT: PASS"                    + both hashes  -> ACCEPTED
  "VERDICT: PASS WITH CONCERNS"      + both hashes  -> ACCEPTED
  "   VERDICT: PASS   " (whitespace) + both hashes  -> ACCEPTED
  "this code does not pass review"   + both hashes  -> refused
  "VERDICT: PASS" with no hashes                    -> refused
  "VERDICT: FAIL"                    + both hashes  -> refused
```

The two round-1 holes are closed: the prose "does not pass" no longer passes, and a review that does not quote the
current code hashes cannot license a fit. The pin now comes from the registry (`:83-95`) rather than
`sorted(glob)[-1]`, and correctly refuses `require_own` today because pin 06 does not list either file.

### R2-7. CONCERN — the provenance hash covers the whole shared scene-statistics file, which the FRESH-S extraction will change

`input_hashes()` records the sha256 of `naip_scene_stats.parquet` (`r4c1.py:242-246`) and `load_history` refuses if
it has changed since the build (`:303-313`). The intent is right, but the scope is wrong: that file is the shared,
append-only output of the extractor (`r4hist.extract` → `ROOT/naip_scene_stats.parquet`), it grew from 6,291 to
9,837 DOQQ rows during this review, and §24.8 says FRESH-S history is extracted "by the same code after the lead's
stamp of this entry and before the FREEZE". That extraction will append to the same file and so invalidate every
development history directory, blocking `fit`/`eval` with "built from other history artefacts" until the medians
are rebuilt — for a change that cannot affect the development rows at all. Hash the DOQQ subset actually consumed
(the `naip_item_id` set from `row_pairs`, with its statistics) rather than the whole file. The same applies, less
urgently, to `index_parts` and `shards`, which are recorded as *name lists* (`:251-252`) and will also grow.

### R2-8. CONCERN — `codepin` skips its own hash check when the registered row carries no `sha256`

`lite_r4_c1_train.py:92-95`: `want = (last.get("extra") or {}).get("sha256")`, then `if want and sha != want`. A
registered `lite_r4/code_pin` row without an `extra.sha256` field silently disables the entry-file check, leaving
only the per-file hashes inside that entry — which the entry itself supplies. Make the field mandatory. Two smaller
points on the same function: `pins[-1]` takes the last matching row in registry order rather than the highest pin
number (normally the same, but an appended erratum or supersede row would take over), and it filters on
`experiment` alone — neither `workstream` nor `extra.written_by` is checked, unlike
`lite_r4_valpm7.require_stamp` (`:198-208`), which checks both.

---

## Verified correct in round 2 (re-checked on the current files)

* **Finding 5 closed.** `row_pairs` now raises on any `(chip, year)` duplicate and on any chip over the cycle cap
  (`r4c1.py:126-134`). Executed: a clean `pairs_dev.parquet` gives 50/50 chips at ≤ 4 cycles; injecting one
  duplicate row yields `pairs_dev.parquet holds 1 (chip, year) duplicates: §24.8 fixes one item per year`.
* **Finding 8 closed.** `arm_config(..., zero_history=True)` now returns
  `arm='r4_c1_histlite_C1a_ablation'` (`r4c1.py:476-478`), matching `run_dir`'s suffix, so the ablation no longer
  shares the main arm's registry `model` and `stage_eval`'s checkpoint-identity check (`:364-365`) now
  discriminates. Verified by execution.
* **Finding 6 closed.** `anchors_of` applies the anchor store's three guards itself for the VAL-PM7 file — no
  duplicate uid, every row covered, exact row count — plus a finiteness check (`lite_r4_c1_train.py:219-227`), and
  checks the row count for the national block too (`:230-231`).
* **Finding 10 closed.** `tensors_of` calls `R4.assert_disjoint` on every frame a fit or an evaluation touches
  (`lite_r4_c1_train.py:236-238`).
* **Finding 3's primary gate works.** `assert_store_complete` refuses right now, as it should:
  `the history store has 9748 of 22039 requests not yet attempted`, and `stage_history` calls it before any build
  and records `store_state` in the run config and the registry row (`lite_r4_c1_train.py:254-258, 283`). `uid.json`
  is written last (`r4c1.py:228-229`), so a refused build cannot be loaded.
* **`aug_doqq_stats` shape handling is right.** `_band_map` expects `(N, 4, k)` and indexes `p["gamma"].view(-1,1,1)`
  / `p["gain"].unsqueeze(-1)`; the function reshapes mean and std to `(-1, 4, 1)` and back to `(-1, 4, 1, 1)`
  (`r4c1.py:370-374`). Confirmed by running it.
* **Round 1's verified items still hold** on the current file: band order (`BANDS` ↔ `layers.json` ↔
  `stac.NAIP_BANDS`), `crop_resize` arithmetic and its `gsd > 1.0` refusal, the all-invalid `nanmedian` path, the
  unique 13-channel stem, `load_leader`'s exact reproduction of the leader's decoder output with zero history, the
  ablation zeroing all nine channels while keeping DOQQ standardisation, the VAL-PM7 anchor being bit-identical to
  the comparators', and the line-by-line correspondence of `train` with `fit.train` (seeding, param groups,
  schedule, AMP, clipping, `loss_event`, and the `randint(0,4)` → `randint(0,2)` → `radiometric` draw order). The
  augmentation block now consumes the generator in the same order with one extra, RNG-free call
  (`aug_doqq_stats`, `r4c1.py:524`), so the draw sequence is unchanged.

### NOTE — `_band_map`'s DN clamp distorts the mapped std for ~5 % of DOQQs, immaterially

`fit._band_map` clamps to `[0, 255]`, so where a DOQQ's `mean − std < 0` or `mean + std > 255` the half-difference
estimate of the mapped std is compressed. Measured on a synthetic stress case the ratio to `|gain|·std` falls to
0.55–0.65 (worst 0.12); on the real population 522 of 9,837 history DOQQs (5.3 %) are affected, almost all NIR
(471 with `mean − std < 0`, 48 with `mean + std > 255`). The consequence is negligible: the affine-only residual is
0.0143 mean on those DOQQs against 0.0003 on the rest — roughly 0.3–0.6 DN. Recording it only so nobody re-derives
it. It is also the project's own frozen rule, faithfully applied.

---

## What I did NOT check in round 2

1. **I still ran no stage end to end and touched no GPU.** All round-2 experiments were CPU-only in my scratch
   directory: importing both modules, exercising `input_hashes`, `store_state`, `assert_store_complete`,
   `row_pairs`, `arm_config`, `run_dir`, `aug_doqq_stats`, `stack_channels`, `codepin` and `require_review` (the
   last against a scratch `PREREG` directory, with `R4.PREREG` restored afterwards), plus read-only reads of the
   store index, `requests.parquet`, `pairs_dev.parquet` and `naip_scene_stats.parquet`. Nothing under
   `/shared/data03/bcheng/lite_r4` was written, and no file in the repository was modified except this record.
   Because of R2-1, `build_history` and `load_history` cannot be exercised at all until `R4` is imported, so their
   post-fix behaviour — including the `inputs_sha256.json` round trip and the `cycles_recorded_not_ok` counting on
   real rows — is **unverified by execution**. Re-review should start there.
2. **GPU step time and the segment budget** (R2-B): taken as reported; only the arithmetic was checked.
3. **The labelled chip's sub-pixel footprint convention** against `r4hist`'s 256 m / 1.0 m grid — unchanged from
   round 1, still not traced. A systematic origin offset between the two grids would bias the difference channel
   everywhere and nothing I ran would show it.
4. **Realised inter-cycle co-registration**, which bounds how much of the difference channel is misregistration
   rather than change. Should be measured on a sample before the arm is credited; it bears directly on G4.
5. **`r4hist.py` and `build_lite_r4_history.py`**, both pinned and out of scope. I read `r4hist` only as far as the
   storage conventions and the one-item-per-year guarantee, and I did not audit `naip.sites_in_items`,
   `read_naip_chips`, `resample_to_grid` or `naip_scene_stats`. In particular I did not investigate the
   `error:ModuleNotFoundError` class in the extraction index beyond counting it — 467 such rows exist and all were
   retried to `ok`, but the extractor's resilience to that fault is the extraction half's business.
6. **Float16 precision** of the stored median against the real signal (range checked, precision not).
7. **The parity twins (S5-hist, S8-hist, P3b-hist), S12, the G2 counting code, the B4 draws** and
   `lite_tf25_look.py`'s refit machinery — none is in these two files.
8. **Registry-wide multiplicity and the §24.9 GPU-hour total** — not counted. The script still does not write to
   `launch.LEDGER`.
9. **Stamp conditions 1–5**, taken as satisfied per `M7_results_backlog.md` R4-7 without re-verification. Condition
   6 is the only one in scope.

I fixed nothing, and I did not undo the author's changes. No file in the repository was modified by this review
except this record.
