# SENTINEL-Orbit (M2) — lead rulings on the dev_v5m build-gate review: G-01 to G-07

Written by the campaign lead, 2026-11-12 05:29 EST (time taken from `date` run in the same command that generated
this file). This file is the ruling of record on the independent review of the L-01 / L-03 / L-04 diff. Where it
differs from any message, this file wins, byte for byte. Annex A reproduces the message in which these rulings
were first sent to the workstream, verbatim.


The review's verdict is `fix_then_rereview` and the lead upholds it. **No gate row is written. The value-reading
dev_v5m build remains shut.** The gate row will be written only after a scoped re-review passes, and its six
reviewed hashes will be recomputed by the lead at that moment, not taken from this file.


## 0. What was reviewed, and the hashes this ruling rests on

Review: `review.md` sha256 `c4f0a6ab3639d29fd88837a0104d015cc9b6a0e3e62af39834a7acf426c37cbb` and `review.json`
sha256 `4c36251d0e6835fd00f777cef4bbcdbd66662c24c9aab4ee7c476efe4ec85fa2`, by a reviewer independent of the code,
08:34–09:20 UTC on 2026-11-12. Specification: `orbit_arch_v2_lead_rulings_02.md` sha256
`61a3e4cbcba83495237274316be860bed72f32c34c7460656562b86e2a4ae097`, mode 0444. Registry state asserted by this
generator at write time: 0 rows of `orbit_arch_v2/dev_v5m_build_gate` and 0 rows of `orbit_arch_v2/dev_v5m_build`,
out of 82338 result rows, scanned on the parsed `experiment` field and not on a line substring.


The table below gives, for each file, the hash **the review verified** and the hash the file carried on disk when
this ruling was generated. The two differ wherever the workstream has already begun applying G-01 to G-06, which
it was told to do as soon as the rulings were sent. The reviewed hashes are asserted by this generator against the
review's own table, not against disk; a disk assertion would have been a false claim of exactly the kind ruling
G-03 is about, and the generator refused to write the file until this was corrected.


| file | sha256 the review verified | on disk at write time | moved |
|---|---|---|---|
| `scripts/data/orbitv2_build_dev_v5m.py` | `40344158cbe2ae16d96124e4f5c53ba51468adf117c934cb5e1618111316474d` | `0068e21987ac899f8b46df7b049e8fef66ef831260c5073fbc9f48358ae974a4` | **yes** |
| `sentinel/models/orbit_v2/devm.py` | `22c0dbd1d1b319b04fd953579e3ffce849119da38a0383779fd8940ed9b13630` | `063b426f17d5270f8bb3c919122fa3aa8f76b2955818b70e2d08cccdbe499f7f` | **yes** |
| `sentinel/models/orbit_v2/context.py` | `d9cc986f1b7085b2859a6b7f677a2afb9a28c1b377c25134290869663ec8b423` | `1db17de58c4a9a34cfbd386352312d34f35325e3be0e800931adbeb70e57ee90` | **yes** |
| `sentinel/models/orbit_v2/looks.py` | `05f70a47dfadd8ed4eab2e82cf21f55c0d241677895ce45eab1771014605415b` | `9de5c375e1e0d13125090bcd60b224ba2a8669dfdbe39e25ae70c21cc0e5eaa7` | **yes** |
| `sentinel/models/orbit_v2/targets.py` | `99495fa790a193cef5957a52f00ec7d667ee235abfe3a054bcc79ec59cbe6ed9` | `99495fa790a193cef5957a52f00ec7d667ee235abfe3a054bcc79ec59cbe6ed9` | no |
| `sentinel/models/orbit_v2/stamp.py` | `370ea2667169738630c140ac26b8ea13b8fb9294f3b2771779f9dc0563a436db` | `370ea2667169738630c140ac26b8ea13b8fb9294f3b2771779f9dc0563a436db` | no |
| `sentinel/models/orbit_v2/m7keys.py` | `99c94712083e04e53c0fdbb72111d643dd86579b723bd4c7c6f4b7d55e490157` | `99c94712083e04e53c0fdbb72111d643dd86579b723bd4c7c6f4b7d55e490157` | no |
| `tests/test_orbit_v2_devm.py` | `e1fd2f774ca908902913dd74aa42a59d792fd9641afa76086778a125119f5e10` | `e1fd2f774ca908902913dd74aa42a59d792fd9641afa76086778a125119f5e10` | no |
| `tests/test_orbit_v2_context.py` | `c15e33788fd15342b343d672c38d547956ca46a13941547c41c3783d8acb38f4` | `c15e33788fd15342b343d672c38d547956ca46a13941547c41c3783d8acb38f4` | no |
| `tests/test_orbit_v2_builder.py` | `9648c6205dbfbc6b2cc5125b823f88375c75e5826e9c6ff67425498cbde05b04` | `05ae9a4bc904f27e4ba096c492e71e40eb77acda31c61461892eb8d01ba87831` | **yes** |

`looks.py` is the one file that had already moved **before** this ruling and for a different reason: the review
verified `05f70a47dfadd8ed4eab2e82cf21f55c0d241677895ce45eab1771014605415b` and disk carried
`9de5c375e1e0d13125090bcd60b224ba2a8669dfdbe39e25ae70c21cc0e5eaa7` from 08:48:59 UTC, while the review was still
open. That difference is ruling G-03 and it is the lead's error, not the workstream's. The other moved files moved
after the rulings were sent, which is the fixes being applied.


## 1. G-01 — the `item_id` clause of the L-04 audit is narrowed, and the narrowing is a deviation

**The defect.** The audit's protected-key sets are `row_src_id`, `item_id` and site-dates
(`scripts/data/orbitv2_build_dev_v5m.py` l.578-580 of the reviewed version, which the lead read directly before
issuing this ruling), alongside row ids and chip ids, and the audit raises if any protected identifier appears in
any string column of `table.parquet`. The review measured that 10,266 of the 54,733 dev_v5 base rows — train
7,273, val 2,993, across 2,449 scenes — carry an `item_id` that is also the `item_id` of a protected key row.
`check_base_rows` is one-to-one, so those rows cannot be dropped. Therefore **no run of this code can produce the
cache**, and the failure would arrive after the build row is appended, spending the one permitted build.


**The ruling, and why it is a narrowing rather than a repair.** `item_id` is a Sentinel-2 scene identifier: many-
to-one over rows. The other four sets — `row_id`, chip ids, `row_src_id` and site-dates — identify a protected
*row*, and the review confirmed the dev base overlaps them on row ids 0, chip ids 0, src ids 0 and site-dates 0. A
scene id identifies one satellite acquisition, which covers sites of every role, so an 18.8% overlap is the
expected consequence of a site-level split over shared imagery, not a defect in the split. A clause that makes the
artefact impossible to produce for every possible input is not a protection; it is a drafting error, and it is the
lead's.


Accordingly:

(a) `protected_item_ids` is removed from the sets on which the audit raises. The four remaining sets keep raising,
unchanged, and the minimum-size guard of (100, 100) continues to apply to them.

(b) It is replaced by a **disclosed count, not by silence**. The audit computes the number of dev base rows and
the number of distinct scenes that share an `item_id` with a protected key row, and writes both into `info.json`
under `shared_scene_disclosure`. A test asserts that the figures are computed and recorded — **not** that they are
zero. A protection that was removed and left unmeasured would be worse than the over-broad clause it replaced.

(c) One further figure is required before the lead will sign the re-review: the count of distinct `(site_id,
item_id)` pairs shared between dev base rows and protected key rows. Same site plus same scene is the same site-
date, which the site-date set already forbids, so the expected answer is 0. It is to be measured and reported, not
assumed.

(d) Every write-up that reports a dev_v5m number states the disclosure. The form of words: imagery scenes are
shared between roles because one acquisition covers sites of every role; 10,266 of 54,733 dev rows, across 2,449
scenes, share a scene with a protected row; and no protected row id, chip id, source id or site-date appears in
any dev artefact.

(e) Whether shared *pixels* for different sites constitute input leakage is a separate question, governed by the
pre-registered site-level split rule and not by the identifier audit. The audit does not settle it and may not be
described as if it did.


**The honesty clause.** This ruling narrows a clause the lead wrote, after seeing the measurement that the clause
fails. It cannot be called a blind decision and is not presented as one. What preserves it from being a
convenience is that the narrowing is forced: there is no input for which the stamped clause permits a build, so no
choice of data could have been favoured by changing it. The alternative — abandoning the dev_v5m route — would
have been the only other reading, and it would have been a worse one for a drafting error.


## 2. G-02 — the eleven protected chip ids in the L-03 pin: fix, fail closed

**The defect.** 93 AquaCorr `sensing_time_utc` strings lack fractional seconds. Under pandas 2.3.3 format
inference they are coerced to NaT by `devm.sensing_date` and by the builder's own `pd.to_datetime(...,
errors="coerce")`. Those chips are never classified, so their rows never enter the protected set, yet `pin_table`
takes every index chip — and 11 of the 93 are chips of frozen-rule-protected AquaCorr request rows (7 role-test, 4
tblock-test). They reach the pin. The audit cannot catch them because it is the same set. The review reproduced
the whole construction from keys only: 217,133 kept, 90,615 withheld, index 307,748, and of the 75,203 distinct
chips of protected rows that fail QC, 75,192 are withheld by their own keys and 11 are not.


**The ruling.** Fix, in the fail-closed form, with no discretion:

(a) `devm.sensing_date` and the builder's AquaCorr parse both use `format="ISO8601"`, which the review confirmed
parses all 93.

(b) Neither coerces. A value that does not parse raises, reporting the count and the offending *string shape*,
never a value.

(c) Independently of the parse, and as the durable guard: `build_pin` withholds every index chip that was not
**positively classified** as non-protected. Unknown means withheld. This is the same rule the lead applied to
`sentinel/core/gpu.py` on 2026-11-12 — an unreadable state is never treated as a clear one — and it is the general
rule of this project. A parse fix alone would leave the artefact correct by accident; (c) makes it correct by
construction.

(d) The keys-only construction check is re-run and the kept, withheld and index counts restated, with the 11 now
withheld.

(e) Tests: a timestamp without fractional seconds parses; an unparseable timestamp raises; an index chip that was
never classified is withheld.


## 3. G-03 — a file under open review was edited, and the process error is the lead's

The lead authorised the §6.4 descriptive-comparator change to `looks.py`, `claims.py` and `comparators.py` while
an independent review of `looks.py` was open, and told neither the workstream nor the reviewer. The review records
that `looks.py` changed on disk at 08:48:59 UTC, ten seconds after its own mid-review hash check and after its
test run: reviewed at `05f70a47dfadd8ed4eab2e82cf21f55c0d241677895ce45eab1771014605415b`, now
`05f70a47dfadd8ed4eab2e82cf21f55c0d241677895ce45eab1771014605415b`.


**One fact the lead verified rather than assumed, because the ruling turns on it.** `looks.py` is **not** in
`REVIEWED_FILES`. The six are, in the builder's own order: `sentinel/models/orbit_v2/targets.py`,
`sentinel/models/orbit_v2/context.py`, `sentinel/models/orbit_v2/devm.py`, `sentinel/models/orbit_v2/stamp.py`,
`sentinel/models/orbit_v2/m7keys.py`, `scripts/data/orbitv2_build_dev_v5m.py`. The mid-review edit therefore does
**not** change the gate row's `reviewed_sha256` and does not weaken the gate mechanism. Saying otherwise would
have overstated the harm.


**What it does affect**, stated no more widely than is true: `looks.py` is inside the Test-S scoring-code closure
through `V2_GLOBS`, so that closure hash moves; and the lead's own hash record for `looks.py` was stale, so the
review's pin-path finding is verified against a version no longer on disk.


**Ruling.** The re-review re-verifies the pin-path claim against the file as it now stands, limited to the
`DATA_PIN_SPECS` region and the new descriptive-column rule. From this point no file under an open independent
review is edited; where a change cannot wait, the lead tells both the workstream and the reviewer and that file's
review restarts. The lead will not authorise such an edit silently again.


## 4. G-04 — the check-then-register window: fix

The review demonstrated, on a temporary registry, that two builder processes launched inside the minutes-wide
window between the gate check and the registration both pass and both register. "Once in total" is check-then-
append, which is not once. Fix: take an exclusive lock on the build experiment; inside it re-check the gate, re-
assert that zero build rows exist, recompute `reviewed_hashes()` and compare, append the build row, release. A
test launching two concurrent processes must leave exactly one build row.


## 5. G-05 — the vacuous ordering test: fix by execution, and a project-wide rule

The build-row ordering test is not a guard. Its needle matches the `def` line rather than the call site, and the
mutant that registers the build row *after* `join_targets` — the exact defect the test exists to catch — passed 14
of 14. The code order itself is correct; the test is vacuous.


Fix: the test records the actual call order, by monkeypatching `register_value_reading_build` and `join_targets`
and asserting the recorded sequence, and the mutant must fail it. **Project-wide from this ruling: a source-text
needle is not accepted as an ordering guard anywhere in this project.** An ordering claim is demonstrated by
execution or it is not demonstrated.


## 6. G-06 — the R-25 size refusal sits outside the cleanup: fix

The size check raises `SystemExit` below the `except BaseException` block that removes a failed cache, so an over-
size cache and its pin survive the refusal. `SystemExit` derives from `BaseException` and the existing handler
would catch it; the only defect is position. Fix: move the check inside the `try`. The lead confirmed the defect
by reading the reviewed version of the builder directly, at the lines the review cites, before issuing this
ruling; it is not taken on the review's word alone.


## 7. G-07 — recovery from a failure after the build row, pre-decided and blind

Decided now, before any build has run and with no result in existence, because a recovery rule invented after a
failure is a rule chosen by its outcome.


(a) A build row, once appended, is never deleted or edited. The registry is append-only and the count of builds
**spent** is what gets reported, not the count that succeeded.

(b) A failure after the build row does not end the campaign, but recovery is not the workstream's to take. It
requires a lead-written 0444 ruling naming the failed build row id, the failure and the fix, and a new lead gate
row citing both.

(c) In code, the "once in total" refusal becomes "any build row exists that is not released by a lead retry row",
and the release must name the failed row id explicitly. A bare `supersedes` is not sufficient: the review
established that the `done` filter ignores it.

(d) At most two such retries for this cache. A third failure ends the dev_v5m route for this round.

(e) Every spent build is disclosed in the data section of the write-up with its failure reason.


## 8. Two escapes that are recorded as limits, not ruled as defects

The review found that a bare chip id with no store prefix in a free column, and an identifier appearing as a
substring of a longer cell, both escape the audit. Neither is a form that anything in the code writes. They are
recorded as known limits of the audit. The matcher is **not** to be widened to substrings, which would raise on
ordinary text and convert a precise guard into a noisy one.


## 9. What this file does not release

No gate row. No value-reading build. No comparator member fitted on real rows. No claim, look or freeze row. The
ssl3 chain and the comparator work are unaffected and continue. When G-01 to G-06 are applied, the same reviewer
returns for a scoped re-review; the gate row follows only if that passes.


## Annex A — the lead's message to the workstream, verbatim

```text
Gate review verdict is fix_then_rereview and I am upholding it: **no gate row is written, and the dev_v5m build
stays shut.** Seven rulings below so the fixes can start now. The rulings file follows and it wins byte for byte;
this message is reproduced in its annex.

**G-01 - the `item_id` clause (blocking B-01). I am narrowing a clause I wrote, after seeing the measurement that
it fails. That is a deviation and it is recorded as one.**
The audit's `protected_item_ids` set (builder l.578) forbids a protected scene id in every string column of
`table.parquet`. 10,266 of 54,733 dev base rows across 2,449 scenes share an `item_id` with a protected key row, so
no run of this code can produce the cache - and `check_base_rows` is one-to-one, so the rows cannot be dropped. A
clause that makes the artefact impossible for every possible input is not a protection, it is a drafting error of
mine.
Why it is right to narrow rather than to drop a row: `item_id` is a Sentinel-2 scene identifier, many-to-one over
rows. The other four sets - `row_id`, chip ids, `row_src_id`, site-dates - identify a protected *row*; a scene id
identifies an acquisition that covers sites of every role. 18.8% sharing is the expected consequence of a
site-level split over shared imagery.
So: (a) remove `protected_item_ids` from the sets the audit raises on; (b) replace it with a **disclosed count**,
not with silence - the audit computes the number of dev base rows and distinct scenes sharing an `item_id` with a
protected key row and writes both to `info.json` under `shared_scene_disclosure`, with a test asserting the figures
are computed and recorded, *not* that they are zero; (c) the four remaining sets keep raising, unchanged,
minimum-size guard included; (d) add one more figure I want before I will sign the re-review - the count of
**(site_id, item_id) pairs** shared between dev base rows and protected key rows. Same site plus same scene is the
same site-date, which the site-date set already forbids, so I expect 0; measure it and tell me, do not assume it.
State plainly in the file and in every write-up that reports a dev_v5m number: imagery scenes are shared between
roles because one acquisition covers sites of every role; 10,266 of 54,733 dev rows (2,449 scenes) share a scene
with a protected row; and no protected row id, chip id, source id or site-date appears in any dev artefact. Whether
shared *pixels* for different sites constitute input leakage is a separate, pre-registered question governed by the
site-level split rule - the identifier audit does not settle it and must not be described as if it does.

**G-02 - the pin's 11 chips (blocking B-02). Fix, fail-closed, exactly as scoped.**
(a) `devm.sensing_date` (l.126-127) and builder l.201 both parse with `format="ISO8601"`. (b) Neither coerces: an
unparseable value raises, naming the count and the offending *string shape*, never a value. (c) Independently of
the parse, `build_pin` withholds every index chip that was not positively classified as non-protected - unknown
means withheld. This is the same rule I applied to `sentinel/core/gpu.py` this morning and it is the general rule
for this project: an unreadable state is never treated as a clear one. (d) Re-run the keys-only construction check
and report kept/withheld/index counts with the 11 now withheld. (e) Tests: a fractional-second-free timestamp
parses; an unparseable one raises; an unclassified index chip is withheld.

**G-03 - the mid-review edit (H-01). The process error is mine and it is recorded as mine.**
I authorised the SS6.4 descriptive-block change to `looks.py`, `claims.py` and `comparators.py` while an
independent review of `looks.py` was open, and told neither you nor the reviewer. One fact I verified rather than
assumed: `looks.py` is **not** in `REVIEWED_FILES` - the six are targets, context, devm, stamp, m7keys and the
builder (l.88-90) - so the edit does not change the gate row's `reviewed_sha256` and does not weaken the gate. What
it does affect is real but narrower: `looks.py` is inside the Test-S scoring-code closure via `V2_GLOBS`, so that
hash moves, and my own record for `looks.py` was stale - the pin-path finding was verified against `05f70a47...`
and disk now holds `9de5c375...`. Ruling: the re-review re-verifies the pin-path claim against the file as it now
stands, limited to the `DATA_PIN_SPECS` region and the new descriptive-column rule. From here, no file under an
open independent review is edited; if a change cannot wait, I tell both sides and that file's review restarts.

**G-04 - the check-then-register window (R-01). Fix.** Take an exclusive lock on `BUILD_EXPERIMENT`, then inside it
re-check the gate, re-assert zero existing build rows, recompute `reviewed_hashes()` and compare, append the build
row, release. A test launching two concurrent processes must leave exactly one build row.

**G-05 - the vacuous ordering test (R-02). Fix by execution, not by text.** The test records the actual call order
(monkeypatch `register_value_reading_build` and `join_targets`, assert the recorded sequence); the mutant that
registers after `join_targets` must fail it. Project-wide from now: a source-text needle is not an ordering guard.
This one passed its mutant 14 of 14, which means it was never a guard at all.

**G-06 - the R-25 size refusal (R-03). Fix.** Move the size check inside the `try`. `SystemExit` is a
`BaseException`, so the existing handler already removes the cache and its pin; the only defect is that the check
sits below the block at l.667-670.

**G-07 - recovery, pre-decided now, blind to any result (R-04).** A build row once appended is never deleted or
edited. A failure after it does not end the campaign, but recovery is not yours to take: it needs a lead-written
0444 ruling naming the failed build row id, the failure and the fix, plus a new lead gate row citing both. In code,
the "once in total" refusal becomes "any build row exists that is not released by a lead retry row", and the
release must name the failed row id explicitly - a bare `supersedes` is not enough, since the `done` filter ignores
it. At most **two** retries for this cache; a third failure ends the dev_v5m route for this round. Every spent
build is disclosed in the data section with its reason, so the reported figure is builds spent, not builds
succeeded.

Two notes the reviewer raised that I am not ruling as defects: a bare chip id with no store prefix in a free
column, and an id as a substring of a cell, both escape the audit. Neither is a form anything in the code writes.
Record them as known limits of the audit in the file; do not widen the matcher to substrings, which would raise on
ordinary text.

When G-01 to G-06 are applied, tell me and I will send the same reviewer back for a scoped re-review. The gate row
comes after that passes, and I will recompute the six hashes myself at that moment. ssl3 and the comparator work
are unaffected - carry on with them.
```
