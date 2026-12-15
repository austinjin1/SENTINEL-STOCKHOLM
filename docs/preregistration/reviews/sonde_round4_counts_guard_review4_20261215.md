# Independent re-review — M1 SENTINEL-Sonde round 4: the RQ4-1 exact-G counts guard, **revision 5** (2026-12-15)

**Reviewer:** independent reviewer (AI-assisted), reporting to the project lead. No workstream. Fourth pass, scoped.
**Scope:** the two questions the lead set — the expectation's provenance and shortfall behaviour, and the null-HUC4
pre-flight predicate — against rulings `37dae0dba6aa` (`db7f99710c8a4822…`) and `f04030821d9e`
(`8f0bdeea45f5dd27…`), plus brief §4e (`21ece4397c1f03c9edb217097c2f87805236497c4eef8b0b654a027f96dc88c3`).
Revision-3 items (the equivalence claim, B1, B2, C1–C3) are out of scope and were not re-opened, except where
noted in §5.

## VERDICT: **FAIL** — 1 blocking defect, 5 minor. **Both scoped questions pass cleanly.**

Everything the lead asked me to verify, I verified, and all of it holds: the expectation tracks the manifest and not
a constant, `665` appears nowhere as an executable literal and the AST test that says so can actually fail, all six
unusable-manifest cases refuse before the ledger write, a genuine shortfall is still refused when the manifest records
more than the sweep finds, and the pre-flight predicate behaves exactly as tabulated in all six cases with no site ID
anywhere in its result.

**The blocking defect is in neither question.** Revisions 2–3 encoded "every pinned site has an hourly file" in
**two** places: the snapshot's expected count and the per-site loop's missing-file refusal. Ruling `37dae0dba6aa`
fixed the first. **The second was not reconciled, and it refuses *after* the ledger write.** Against the real block —
665 hourly files for 729 pinned sites — the guard now passes its expectation check, writes its ledger line, and then
refuses at the first of the 64 hourly-absent sites, **spending the single authorised run and returning nothing.**
That is the exact failure mode ruling `f04030821d9e` was written to prevent, relocated by four lines.

I reproduced it rather than inferring it. The remedy is a two-line change plus one fixture case.

---

## 0. Provenance

**Hashes computed at 2026-12-15T18:37:30−05:00, immediately before this verdict was written**, identical to the
values measured at **18:28:26−05:00** before the review began.

| sha256 | mode | size | path |
|---|---|---|---|
| `876bfffdf59ae269f7e0e5e4c9857748f7897f8853175ccb5a94988a0de1808b` | 0664 | 32,404 | `sentinel/data/newsite_counts.py` |
| `31d3ebaad41a4f2b22b55a6cea3a3d7f6a9a54c0680820d9db0b1b7625afe38c` | 0664 | 10,756 | `scripts/data/sonde_r4_newsite_counts.py` |
| `c4574116bd2323611fe1e2ef4c4569a5646c5679208841d5224f4ed5f43a4c18` | 0664 | 48,561 | `tests/test_sonde_r4_newsite_counts.py` |
| `ac94bebe345ab601866e9f6451d8f9d3d4f2b5844d8a4339815ea3c03d24bbd5` | 0444 | 16,716 | `sonde_round4_code_pins_v10.json` |
| `21ece4397c1f03c9edb217097c2f87805236497c4eef8b0b654a027f96dc88c3` | 0664 | 34,765 | brief revision 5 |
| `db7f99710c8a48220c9b9b2c07409090253b7a9aa4b95095b55de4b5bb5f8f94` | 0444 | 8,614 | expected-hourly ruling (`37dae0dba6aa`) |
| `8f0bdeea45f5dd27464e76a869081cb6ec3398fc975180801553be0cd68430a6` | 0444 | 8,770 | null-HUC4 ruling (`f04030821d9e`) |
| `f209b936e95622ba3619557a255fe7b76fa0e7c4f99add328f99b00dadca961e` | 0444 | 38,594 | `sonde_round4_amendment.md` (unchanged) |

**Review tree.** `/shared/data03/bcheng/review4_m1_counts_20261215/tree`, rsync'd from the repo at **18:30**, i.e.
rebased on pin v10; the three artefacts re-hashed inside it and identical to the table. Every run printed the
imported module's path and sha256 and asserted the path lay inside the tree. The one mutation workspace
(`tree.ast`) was restored and deleted.

**Hygiene.** No GPU; no lock file touched; 4 threads, `nice -n 10`; `/` at 83 GB free. **The real tier was never
read, listed, stat'd or chmodded** — every probe built its own synthetic block under `/shared/data03/bcheng`, and I
did not open `processed/sonde_newsites/manifest.json`. The manifest figures below (665, 1,829) are therefore quoted
from the ruling and the brief, which measured them independently of each other and agree. **§11: every Python ran as
`python -B -I <file>.py`; no `python -c` and no stdin, including inspections.**

---

## 1. BLOCKING — the per-site loop refuses on the 64 hourly-absent sites, after the ledger write

### What the code does

`_count_block`'s per-site loop, unchanged since revision 3:

```python
                try:
                    os.stat(p)
                except FileNotFoundError:
                    raise CountsRefused(
                        f"pinned site {idx} of {len(ordered)} has no hourly file; the block is incomplete and a "
                        "partial block yields a smaller G one-sidedly (lead ruling M2): refused") from None
```

It iterates `ordered = sorted(sites)` — **all 729** — and raises on the first site without an hourly file. The ledger
write is four statements earlier. The refusal even cites "lead ruling M2", the ruling whose premise ruling
`37dae0dba6aa` §2 declared false: "**the M2 ruling's premise was false** … 64 of the 729 pinned sites have no hourly
file by record, not by loss."

### Reproduced, in the real block's shape

A synthetic block with an **honest** manifest recording fewer hourly files than there are pinned sites — 2 of 3,
the same shape as 665 of 729. Denominator: 1 configuration.

```
  pinned sites: 3 | hourly files present: 2 | manifest n_files['hourly']: 2
  expected_hourly(sites, root) -> 2
  first snapshot hourly count  -> 2
  count_block -> REFUSED: pinned site 3 of 3 has no hourly file; the block is incomplete and a partial block
                yields a smaller G one-sidedly (lead ruling M2): refused
  LEDGER WRITTEN: True | lines: 1   <-- the single authorised run was CONSUMED
```

The expectation check passes, the pre-flight passes, the snapshot passes, **the ledger line is written**, and then
the run dies. Against the real block the index in that message would be the position of the first of the 64
hourly-absent sites in sorted order, and `authorised_runs` would be spent with no counts row.

### Why no test caught it

The fixture writes an expectation that cannot expose it:

```python
        {"n_files": {"dv": len(SITES), "daily_iv": len(SITES), "hourly": len(SITES)},
```

Every synthetic block is "one hourly file per pinned site" — the one shape the real block is **not**. The twelve new
tests exercise `expected_hourly` as a unit (manifest → 2, six unusable manifests) and the shortfall *above* the
sweep (manifest 3, two files present → refused at the snapshot), but **no test runs `count_block` on a block whose
manifest records fewer hourly files than there are pinned sites.** That configuration is the production one.

### The remedy, which is small

1. **`except FileNotFoundError: continue`** — a missing hourly file is now an expected, manifest-recorded condition
   for 64 sites, exactly as a null HUC4 is for one. The absent site contributes no rows, `aggregate()` already guards
   every lookup with `(s, v) in per`, and G is unaffected (ruling `37dae0dba6aa` clause 10).
2. **Keep the end-of-run `if n_read != n_expect:` check**, which then stops being dead code and becomes the live
   guard: with the skip, `n_read` is 665 on a healthy block, and a file vanishing between the snapshot and the loop
   makes it 664 ≠ 665. The second snapshot catches the same case independently.
3. **Mutant N4 — "per-site missing-file refusal back to `continue`" — is now the required behaviour**, and
   `test_f1_a_file_that_vanishes_only_during_the_loop_is_refused_not_skipped`, whose matcher I asked to be tightened
   to `r"pinned site \d+ of 3 has no hourly file"` in review 2, now pins the defect. After the fix it should pin the
   end-of-run message instead. I note that the matcher I pressed for is part of what froze this in place; the
   tightening was right for revision 3's design and is wrong for revision 5's.
4. **Add the missing fixture shape**: a block whose manifest records fewer hourly files than pinned sites, run end to
   end through `count_block`, asserting it completes and that `n_files_read == manifest n_files["hourly"]`.

Until that is in, the guard cannot complete against the real block, and the attempt costs the authorised run.

---

## 2. Question 1 — provenance and shortfall: **PASS**, all parts verified

**The expectation tracks the manifest, not a constant.** Three manifests, three answers, with `len(sites)` held at 3
throughout, so a constant or a site-count would be visible:

| manifest `n_files["hourly"]` | files present | `len(sites)` | `expected_hourly` |
|---|---|---|---|
| 3 | 3 | 3 | **3** |
| 2 | 2 | 3 | **2** |
| 1 | 1 | 3 | **1** |

**`665` appears nowhere as an executable literal**, by my own independent AST walk of the pinned module (docstrings
stripped): `665 in consts` → **False**; `"665"` inside any runtime string → **False**; occurrences in the raw file
text → **2**, both prose. `729` likewise does not appear as an executable constant.

**The AST test can fail**, which is the part that matters. In a scratch copy I planted `665` twice, leaving all prose
untouched: as a default argument (`_fallback: int = 665`) and inside a runtime string. The test **passed** on the
pinned module and **failed** on both plants, with its own message —
`AssertionError: 665 appears as a literal in executable code; it must be read from the manifest`. It is not a test
that cannot fail.

**All six unusable-manifest cases refuse, and refuse before the ledger write.** I ran them through `count_block`
rather than through `expected_hourly` alone, so the ordering is part of the evidence. Denominator 6:

| manifest | refusal | ledger written |
|---|---|---|
| absent | "manifest.json is absent: the expected hourly-file count has no authority" | **False** |
| not JSON | "manifest.json is not valid JSON" | **False** |
| no `n_files` | "has no usable n_files['hourly'] (got None)" | **False** |
| zero | "has no usable n_files['hourly'] (got 0)" | **False** |
| boolean `True` | "has no usable n_files['hourly'] (got True)" | **False** |
| more than pinned sites | "records 4 hourly files but the sha-pinned list holds only 3 sites: refused as inconsistent" | **False** |

The boolean case is genuinely covered — `isinstance(n, int) and not isinstance(n, bool)` — which matters because
`True == 1` in Python and a bare `isinstance(n, int)` would have accepted it.

**The decisive property — a genuine shortfall when the manifest records MORE than the sweep finds — holds, and I
reproduced it rather than reading the assertion.** Manifest 3, one file genuinely deleted:

```
  -> REFUSED: the snapshot found 2 hourly files for the 3 pinned sites, expected 3: refused.
  ledger written: False
```

This is the test of whether the authority is post-hoc, and it passes: the manifest is adopted because it *would*
catch a loss, not because it matches an observation. Combined with the three-manifest table above, the expectation
is neither a constant nor this run's measurement.

**The snapshot still hashes the manifest.** `snapshot()` includes `manifest.json` and `integrity.parquet` by sha256,
and the pinned test plants a mid-run edit and asserts the "changed during the counts read" refusal; the suite passes.
So the authority is tamper-evident by the mechanism refusal 8 was built for — which, as ruling `37dae0dba6aa` clause
8 says, is the snapshot's before-and-after hash, not any field inside the manifest.

---

## 3. Question 2 — the pre-flight predicate: **PASS**, all six cases

`check_huc4_assignable(sites, root, declared=...)`, run directly over synthetic blocks. **Denominator 6**; site IDs
in the result or message: **0 in all six**.

| # | case | result |
|---|---|---|
| 1 | declared `n=1`, jurisdiction matches | **PERMITTED** — `{'n_without_huc4': 1, 'declared_n': 1, 'declared_state': 'British Columbia', 'n_with_huc4': 2}` |
| 2 | nothing declared (`n=0`) | **REFUSED** — "1 of the 3 pinned sites have an hourly file but no HUC4 unit; the authorisation declares 0" |
| 3 | declared 1, found 2 | **REFUSED** — "2 … declares 1" |
| 4 | declared 1, found **0** | **REFUSED** — "0 … declares 1" — the predicate is symmetric |
| 5 | count matches, jurisdiction `"Ohio"` | **REFUSED** — "1 of the 1 site(s) without a HUC4 unit are not in the declared jurisdiction ('British Columbia')" |
| 6 | null HUC4 but **no hourly file** | **PERMITTED** and ignored — `n_without_huc4: 0` |

Case 4 is the one that is easy to get wrong and is right: `len(found) != want_n` is an inequality in both
directions, so a declared exclusion that has *gone away* refuses too. Case 5 is the one that makes the check about
data integrity rather than bookkeeping: a US site that lost its HUC4 is caught even though the count matches, because
the jurisdiction is checked per found site, not in aggregate. `has_huc4` is `bool(h) and len(h) >= 4`, so `None`,
`""` and a short string all fail it, and the pinned list has 0 sites with a `huc` shorter than four characters.

The pre-flight is called at `_count_block` line 466, **before `relock_stragglers`, before the first snapshot and
before the ledger write** — verified by reading the call order and confirmed by every refusal above leaving no
ledger line.

**No site ID in the pre-flight's result**: the returned dict is `n_without_huc4`, `declared_n`, `declared_state`,
`n_with_huc4` — counts and a jurisdiction the ruling already discloses. Identity is never used.

**`aggregate()` excludes rather than raises**, verified by calling it on a block containing a `huc: None` site with
a full set of synthetic counts: it returned instead of raising `TypeError`, reported `population_sites` **2 of 3**
pinned, `excluded_no_huc4 = {"n": 1, "n_pinned": 3}`, and **no site ID anywhere in the aggregates**. The disclosure
is emitted verbatim and contains, as the ruling requires, "structural", "NOT a missing value", "United States
Hydrologic Unit Code", "EXCLUDED from G's population" and the ruling row `f04030821d9e`. The exclusion is applied to
both the `primary` and `S1b` populations.

---

## 4. The population arithmetic — recomputed, and one composed figure is wrong

Recomputed from the sha-pinned list (`6200a77cbdb0bb79…`, verified against `NG.LIST_SHA256`) and `tiers_v2`.
**Denominator 729.** Every standalone figure in the entry and both rulings is exactly right:

| quantity | measured | entry/ruling |
|---|---|---|
| sites failing `has_huc4()` | **1** — `state='British Columbia'`, `class='stream'`, `tz='PST'`, 2 declared variables | 1, BC, stream, PST, 2 |
| sites with a `huc` shorter than 4 | **0** | 0 |
| primary nominal | **644** | 644 |
| primary with a HUC4 | **643** | 643 |
| S1b nominal / with a HUC4 | **598 / 597** | 598 / 597 |
| G site population | **728** | 728 |
| distinct HUC4 over sites with a `huc` | **122** | 122 |
| distinct HUC4 in primary-with-HUC4 | **114** | 114 |

The excluded site is **not** in the hard tier and **not** in the legacy set, so it sits inside the 644-site primary
population — which is also why my review-1 measurement of "115 distinct HUC4 in primary" was one too many:
`str(None)[:4] == 'None'` counted as a unit. 115 − 1 = 114.

**The disjointness warning is correct; the composition offered in its place is off by one (m-1).** The excluded site
is hourly-*present*, so it is indeed not one of the 64 hourly-absent sites, and 64 + 1 = 65 would be wrong. But §4e
then says: "Primary goes 644 → 643 by this ruling; separately, **585 of those 643** are hourly-reachable." Those two
cuts compose, and the composition is 584, not 585:

- primary 644, of which 59 are hourly-absent (registered row `1cd1acee4f60`) → **585 hourly-reachable of 644**;
- the excluded site is hourly-present, so it is **one of those 585**;
- removing it leaves **584** sites that are both hourly-reachable and HUC4-bearing, out of 643.

So "585 of those 643" cannot be right: 585 is a count over 644. The correct statements are "585 of 644 are
hourly-reachable; 584 of those also carry a HUC4", or "584 of the 643". **No number used by the code is affected** —
`aggregate()` computes `population_sites` itself (643 for primary) and the row carries no reachability figure — and
the HUC4-unit ceiling the lead checked the thresholds against (114 nominal, 110 reachable) is computed over
HUC4-bearing sites and is untouched. It is a disclosure-arithmetic error in prose the ruling makes mandatory, so it
should be corrected before the stamp.

---

## 5. Minor, and one scope note

**m-1 — the 585/643 composition.** §4 above. Correct to 584 of 643, or restate the two cuts separately.

**m-2 — the brief's headline test figure is two revisions stale.** §4 of the brief still reads "**Tests: 65 of 65**
(37 → 55 → 65 across the three revisions)" in two places, while the suite now **collects 82 and passes 82** (0
failed, 0 errored, 0 skipped, 0 warnings, 0 garbage trees, exit 0, counted from the `-rA` lines in my rebased tree).
The ruling's "65 → 76" was revision 4's figure; revision 5 is 82. The same class of staleness as brief §8 in review 2.

**m-3 — a stale comment states an identity that is now false.** The M20 backstop comment still asserts
"`len(ordered) == len(sites) == n_expect`". With the manifest expectation that is 729 == 729 == **665**. The
sentence is the stated justification for an equivalence claim the lead has already accepted; it should be corrected
when B-1 is fixed, since the fix changes what the backstop guards.

**m-4 — `n_with_huc4` over-counts when a null-HUC4 site has no hourly file.** It is computed as
`len(sites) - len(found)`, and `found` excludes sites without an hourly file, so case 6 above reports `n_with_huc4:
3` where only 2 sites carry a HUC4. In the real block the excluded site *has* an hourly file, so the field reports
728 and matches the ruling. Cosmetic, but the name invites the other reading.

**m-5 — the superseded authorisation record is still on disk, at 0444.**
`docs/preregistration/sonde_round4_counts_authorisation.json` exists, sha256
`9ad190485ad8223cdc05c8987af13ef38a398555e76b686daff51a04a51d1bda` — the record ruling `37dae0dba6aa` clause 12
invalidated. It pins the **revision-3** shas (`script_sha256 d69b87fa…`, `module_sha256 8ca16309…`), names pin entry
v8, and carries no `excluded_no_huc4` field. It **fails closed twice over** — `authorise()` refuses on the script sha
before anything else, and the absent declaration would make the pre-flight refuse — so nothing is armed. But its
`basis` reads "The guard passed its third independent review… `authorised_runs` is 1", which is what a reader
glancing at the directory will see. Replace or remove it rather than leaving it beside the new one.

**Informational — the two governing rulings are not in the pin entry.** v10 pins the amendment and ruling 01 but not
`sonde_round4_lead_ruling_expected_hourly_20261215.md` or `…_null_huc4_20261215.md`. Both are stamped registry rows
whose `config` carries their sha256 (`db7f99710c8a4822…`, `8f0bdeea45f5dd27…`), so they are tamper-evident by that
route; consistent with how the F1–F4 ruling was handled. Noted, not a defect.

**Scope note.** Nothing in revision 5 disturbed the revision-3 findings, with one exception I have reported above
rather than re-opened: the C2 matcher I asked for in review 2 now pins B-1's defect (§1 remedy 3). The driver diff
rev3 → rev5 is **23 lines, all inside `aggregate()`** — the HUC4 exclusion from both populations,
`population_sites`, and the disclosure block — and nothing else moved with it. The module diff is 124 lines:
`expected_hourly`, `has_huc4`, `check_huc4_assignable`, the call site and prose. The per-site loop is byte-identical
to revision 3, which is the defect. Pin v10 is exactly as claimed: **0 added, 0 removed, exactly 3 of 81 shared keys
changed**, 0 of 81 mismatched when re-measured with `pins.pin_of`, `verify_entry(must_pin=…)` → row
**`6cf864b1a02b`**. One test was removed and replaced
(`…comes_from_the_pinned_list_not_from_an_observation` → `…comes_from_the_manifest_not_from_an_observation`),
which the ruling requires, and 12 were added; no assertion was weakened.

---

## 6. What the lead should do

1. **Do not write the authorisation record yet.** Fix B-1 — `continue` on a missing hourly file, keep the end-of-run
   comparison, re-point the vanish test's matcher, and add the missing fixture shape. Roughly ten lines including
   the test.
2. **Require one new test by name**: a block whose manifest records fewer hourly files than there are pinned sites,
   driven end to end through `count_block`, asserting it **completes** and that `n_files_read` equals the manifest's
   count. That is the production shape, and its absence is why three reviews and a real run did not surface this.
3. **Correct m-1 in the entry** before stamping, since the disclosure is mandatory wherever G's population is stated.
4. **Replace or remove the superseded authorisation record** (m-5). When B-1 is fixed, `module_sha256` changes again:
   the current value is `876bfffdf59ae269f7e0e5e4c9857748f7897f8853175ccb5a94988a0de1808b`, and ruling
   `f04030821d9e` clause 18's `2d73a558c0ca…` is already two revisions stale.
5. **For the record on what did work.** Both scoped questions pass without qualification, and the manifest re-bind is
   the right answer to the right question: it tracks the manifest, it refuses six ways when the manifest cannot bear
   the weight, and it still refuses a real shortfall. M1's refusal to write 665 in — and the lead's erratum on its own
   ruling — are why this review could check provenance at all. **The guard still has not been run:** no usable
   authorisation, no `$RUNS/sonde/round4/` directory, and **0 of 106,198 registry rows** match
   `sonde_r4/newsite_counts`, re-checked at 18:37:30 after all probing.

---

*Review staged at 0664, unstamped, not chmodded 0444. No workstream file was edited. Hashes in §0 computed at*
*2026-12-15T18:37:30−05:00, immediately before this verdict was written.*
