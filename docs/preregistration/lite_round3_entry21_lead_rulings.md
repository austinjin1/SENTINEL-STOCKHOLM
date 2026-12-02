# SENTINEL-Lite — lead rulings and stamp of entry 21 (round 3), and the L-5 code-state release

Written by the campaign lead, 2026-11-13 16:23 EST (time from `date` in the same command). This file stamps
`docs/preregistration/lite_round3_prereg_20261113.md` (sha256
`30eb9cfa05bcf9cb61e80b804ddb87ab38f3eb4ff40f216f535d30099a0fa379`, 96 lines) as the pre-registration of SENTINEL-
Lite round 3, releases the code state recorded in `litev2_code_sha256_20261113.json` (sha256
`14ebcbb10dd6ede45fc63a243f5f3d55449758cfc9ae399f9478318b7db92f8b`) under L-5, and records two defects the lead
found in the artefacts before stamping them.


## 1. The entry is approved as written

Round 3 runs two counted arms and no more: **`context_free` first and alone in the queue**, then
**`gate_context_free`**. The cap is 2. Standalone `anchor_gate` is dropped, and the entry records *why* — its
premise was the §18.3 decomposition and ablation A3 complicated that premise — rather than letting the arm quietly
disappear; **entry 19 keeps its bytes** as the record of what we believed when we believed it.
`context_heads_only` is excluded on the asymmetry ground: the FiLM layer is zero-initialised and must learn its
way in while the heads' context is present from step one, so a heads-only arm is not half of A3. That is a
mechanism question, and it waits for a round where the mechanism matters.


**The selection rule is fixed here, before any arm runs: the H1 fence filters, and S orders within it.** If no arm
clears the fence, selection falls back to S over all arms and the entry requires us to report plainly that none
cleared it. This removes a real pathology — in round 2 S chose slot 8 at 0.8002 while slot 7 at 0.8619 was the arm
that came closest to clearing the Secchi fence — **without inventing a metric or weakening either test**. The
fence is unchanged, S is unchanged, and only the order of application moves. Selection is applied once, after both
arms are evaluated. Comparators are inherited unchanged and nothing is re-scored.


**The context a round-3 result will be read against is stated in the entry and travels with every number it
produces:** round 2 earned no label, the selected arm failed the H1 Secchi fence against 8 of 26 applicable
baselines on point estimates alone, and a context-aware GBM on RGB+NIR (`lite_gbm_rgbn_ctx`, **36.5106** MdSA on
Secchi, row `dfbd4e66ca9c`) came within 0.81 of our best counted architecture and **ahead of the arm selection
chose**. A round-3 win is read against that, and a round-3 loss would be no surprise.


## 2. Two defects the lead found in the artefacts, and why they were fixed before the stamp

Both were found by checking the artefacts rather than the workstream's report of them. Neither had caused any
harm, because nothing had been fitted; both were corrected before this stamp existed.


**(a) The entry misdated itself by about fifteen and a half hours.** Its header read *"2026-11-13, 00:50 EST, to
the lead's decisions of 00:47 EST"* while the file's mtime was 16:12:15 EST and the lead's decisions had gone out
at about 16:10 EST. The cause was a header carried forward from an earlier draft without re-reading `date` — the
precise failure the campaign rule *read `date` immediately before writing any time* exists to prevent. Because the
entry was not yet stamped and no row cited it, it was corrected **in place** rather than by addendum, and the
corrected header **names the error** instead of silently replacing it. An addendum would have preserved an error
that nothing depended on.


**(b) The code record was malformed, and had been for twenty-three hours.** A fragment of `reason` had been
spliced onto the key `added_since_previous_record`, and in the collapse **two keys were lost outright**:
`previous_record` and `changed_since_previous_record`. The lead traced it: the 03:15 record of 2026-11-12 has all
three keys correctly; `litev2_code_sha256_20261112b.json` (17:05) introduced the splice through a `sed` line-range
delete that removed one line more than intended; today's record inherited it verbatim. The workstream's report
that the record "names the previous record" was **true of its writer script and false of the file** — it had read
the script, not the output. Today's record was rebuilt by a generator that constructs the object explicitly, re-
hashes every file and asserts the key structure before writing.


**`litev2_code_sha256_20261112b.json` is not altered.** It is cited by lead row `0d077940fc5d` and stands as
written, at sha256 `57b2e3c3c15025aabe50651148dc7d32fa5cf73376e0c7454e09598d74018989` with its 2026-11-12 17:05
mtime; this generator asserts both, and asserts that exactly one registry row cites it. The defect is recorded
here rather than edited away.


**Why this blocked the launch, briefly and by choice.** What L-5 actually turns on is the `files` map, which was
sound throughout, so the stamp could have been waved through on the substance. It was not, because the chain of
code records is what lets a reader reconstruct which code produced which number **without trusting either the
workstream or the lead**, and that chain had been silently broken. Minutes of delay against a broken provenance
chain is not a trade worth making. This is not a new bar; it is the record doing what it was always specified to
do.


## 3. What the lead verified independently

Not taken from the workstream's report. Asserted by the generator of this file over 88336 registry rows, which
refuses to write if any of it fails:


(a) The entry is sha256 `30eb9cfa05bcf9cb61e80b804ddb87ab38f3eb4ff40f216f535d30099a0fa379` and contains, verbatim,
each of the four sentences this ruling relies on. (b) The code record is sha256
`14ebcbb10dd6ede45fc63a243f5f3d55449758cfc9ae399f9478318b7db92f8b`, 0444, **no key exceeds 40 characters**, and
all three provenance keys are present and correct. (c) **All 41 files** named in the record's two maps were re-
hashed against disk and every one matches. (d) The only changed file is `fit.py` (`0b2ca79cb3be…` →
`ee10037da9ed…`) and the only added file is `tests/test_litev2_round3.py`, confirmed by diffing the two records'
maps directly rather than by reading either record's own summary of itself. (e) **No registry row names
`context_free` or `gate_context_free`**, so the entry is genuinely written before its arms exist. (f) The two rows
the entry quotes exist and carry the values quoted.


## 4. The L-5 code-state release, and what is authorised

The code state at `litev2_code_sha256_20261113.json` (sha256
`14ebcbb10dd6ede45fc63a243f5f3d55449758cfc9ae399f9478318b7db92f8b`) is **released**. `context_free` may be fitted
on it. Under L-5 any further change to a file of that record voids this release until the lead writes a new code-
state row; the gate arm's code is not written until `context_free` has run, and when it is written the hashes come
to the lead and the workstream waits.


**Authorised: `context_free` only** — three seeds then one evaluation, one card at a time, the chain halting
rather than advancing on any non-zero exit. Under rule 7 the launch names the permitted cards **and** a memory
figure: `SENTINEL_GPUS=0,1,5` with `--min-free-mb 8000`, that list being every card passing all three tests at
launch — no foreign compute process, the memory figure, and the project lock free under `flock -n`. GPU 2 is never
used and is outside the hard cap. If no card passes, the job is not launched at all.


**Not authorised by this stamp:** `gate_context_free` beyond its pre-registration (it needs the gate code, its
tests and a new code-state row), any third arm, any claim, look or freeze, and any change to a threshold, metric
or comparator. The §8a labels remain the only labels available under the fence as written. The F6 cap of 8 for
round 2 is untouched and spent.


## 5. The class of defect

Defect (b) belongs to a family this campaign has now named repeatedly: **an artefact reported from the code that
was supposed to produce it rather than from the artefact itself.** It is the same error as quoting a number
without opening its registry row. The workstream has adopted the rule that anything whose contents it reports is
read back from disk first; the lead holds itself to the same rule, and applied it here — every hash in §3 was
recomputed, not accepted.


The mechanism is worth recording separately from the rule: **editing a generated record by `sed` line-offset, and
not reading the result back, is how a key silently disappears.** Records of this kind are now built by
constructing the object explicitly and asserting its shape before it is written.

