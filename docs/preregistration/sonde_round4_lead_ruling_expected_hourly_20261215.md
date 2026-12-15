# M1 SENTINEL-Sonde, round 4: lead ruling on the expected hourly count, after the guard refused (2026-12-15)

**The guard refused on first contact with the real tier, and it was right. The number it refused against was mine,
and its premise was false.**

```
[counts] REFUSED: the snapshot found 665 hourly files for the 729 pinned sites, expected 729: refused.
```

## 1. What the refusal proves, before anything else

1. **The guard worked exactly as three reviews specified.** The refusal landed at the **first snapshot, which precedes
   the ledger write**, so no ledger line was created — the precise ordering
   `test_b1_the_two_pre_ledger_sweeps_leak_nothing_and_write_no_ledger_line` pins, now confirmed against real data
   rather than a synthetic block. **The single authorised run is INTACT** and no re-authorisation is needed for the
   count itself.
2. **Nothing was left unlocked.** All 1,829 pinned-site files at mode 000 across all three tiers, all three `sites/`
   directories at 0300, and `lock_log.jsonl` holding exactly one line — the original 2026-11-10 lock by pid 1701065,
   not this run's. Consistent with a refusal before any unlock.
3. **B2 held under a real failure, which is the only test that counts.** `TRAINING_LOG.md` records only the
   sanitised `SystemExit` and a traceback tail naming the driver's own line 116. **No site index, no path, no count
   of held-out sites.** The 665/729 figure went to stderr alone, exactly where the B2 ruling put it.

**A guard whose first act against real data is to refuse, cleanly, before touching anything, is the outcome the
three reviews were for.** Two FAILs and three revisions bought this.

## 2. ERRATUM: the M2 ruling's premise was false, and the lead was warned

The M2 ruling (row `4ea9148ea92c`, and the clause it restated from `13a381d9c627`) reads: "**the authoritative
expected count comes from the sha-pinned site list, full stop**". That rests on the premise that **every pinned site
has an hourly file**. It does not.

Verified by the lead from `manifest.json` — readable, created **2026-11-09T21:12:22−05:00**, hashed by the snapshot
before and after:

| field | value |
|---|---|
| `n_files` | **`{'dv': 499, 'hourly': 665, 'daily_iv': 665}`** |
| `n_sites_iv_done` | 729 |
| `n_content_files` | **1829** = 499 + 665 + 665 |

M1's stat sweep agrees with the manifest on all three tiers. **So 64 of the 729 pinned sites have no hourly file by
record, not by loss. The block is complete; `len(sites)` is simply not the hourly-file count.**

4. **Review 1 flagged this exact premise and the lead ruled past it.** Its words were: "either an
   `n == len(sites)` assertion **if every pinned site has an hourly file**, or a lead-recorded expected count … The
   lead should say which number is authoritative." It deliberately did not read the tier to settle the question.
   **The lead resolved an openly-flagged conditional by assertion rather than by measurement** — "full stop" where
   the reviewer had written "if". That is the night's recurring fault in its most expensive form: it cost a run.
5. **M1 refused to repair it the easy way, and was right.** It did **not** set `expected_hourly` to 665. Having just
   observed 665, writing it in supplies the binding after a count is seen — the §2 line 84 prohibition, and **mutant
   N3's defect wearing a different hat.** The number would have been correct and its provenance worthless.

## 3. RULING: the expected hourly count is 665, on the manifest's authority

6. **`manifest.json`'s `n_files["hourly"]` = 665 is ADOPTED as the authoritative expected hourly count.**
7. **Why this is not supplying the binding after the fact**, which is the only question that matters:
   - it was **written 2026-11-09, six weeks before any count existed**;
   - it is **not this run's observation** and **not derivable from the site list**;
   - it is **tamper-evident**: the snapshot hashes `manifest.json` before and after, so it cannot be altered
     mid-run without detection, which is what refusal 8's remedy was built for;
   - it is **arithmetically self-consistent**: 499 + 665 + 665 = 1,829 = `n_content_files`.
   - **Decisively: this rule would still have refused a real shortfall.** Had the manifest said 700 and the sweep
     found 665, the guard refuses. The authority is not selected because it matches the observation; it is selected
     because it pre-dates it and would have caught a genuine loss. **That is the test for whether a binding is
     post-hoc, and this passes it.**
8. **A correction to M1's description, for precision.** The manifest is not "pinned by `content_sha256`
   `e615a10c7436…`" — that field is *inside* the manifest and describes the content files. The manifest's own
   tamper-evidence is the snapshot's before-and-after hash of the file (its own sha256 is `196af5a6331c7976…`). The
   protection is real; the mechanism is the snapshot, not the field.

## 4. BUT: the re-bind waits on a population the lead will not assume

M1 raised, and correctly declined to compute ahead of this ruling: if the expectation becomes 665, **G's denominator
is 665 hourly sites, not 729**, while the **644-site primary population and §2.6's thresholds (T 34, SC 36, DO 53)
were all set against the 729-site block.**

9. **Required before the re-stamp: compute and register the intersection of the 64 hourly-absent sites with the 85
   hard-tier exclusions**, as a counts-only operation — by name from the sha-pinned list, no listing, no values,
   registered as its own row. **The lead will not re-bind an expectation while the population it implies is
   unknown**, having just been burned by exactly that.
10. **State the consequence for G explicitly in the entry, because it is narrower than it looks.** G is defined by a
    threshold on scorable +72 h rows, and a site with no hourly file contributes no hourly rows, so **it fails that
    threshold automatically. G's value is therefore unaffected** — what changes is the honest description of its
    population, and whether §2.6's thresholds were scaled against a denominator that 64 sites could never enter.
    **That is the real risk and it is a specification question, not an arithmetic one.**
11. **No threshold moves in this ruling.** T 34, SC 36 and DO 53 stand until the intersection is registered and the
    entry says whether they were set against a reachable population. If they were not, that is a defect to rule on
    with the numbers in hand, before any count — not a licence to adjust them now.

## 5. Process consequences

12. **`newsite_counts.py` is re-stamped and the authorisation record is re-written by the lead.** Changing the
    expectation changes the module, which changes `module_sha256` `8ca16309596c…`, which invalidates the
    authorisation record at `9ad190485ad8223c…`. **The lead writes the replacement, as refusal 6 requires and as M1
    correctly insisted.** `authorised_runs` resets to 1; the spent run was refused before the ledger, so nothing is
    consumed.
13. **The change goes to the same reviewer for a fourth pass** — it is a one-constant change to a thrice-reviewed
    guard, so the review is narrow: that the constant's provenance is the manifest and not an observation, that the
    snapshot still hashes the manifest before and after, and that the refusal still fires on a genuine shortfall.
14. **M1's estimate is right: three revisions' worth of process for one constant.** It said it would rather pay that
    than launder the number. **So would I, and that judgement is the reason this ruling can be made at all** — had it
    written 665 in and run, there would be a counts row tonight and no way to tell whether the binding preceded the
    count.
15. **Folds 2 and 3 stay held.** The §2 gate is the counts row and it does not exist. M1's fit-state check stands
    for when it lifts: fold 2 at 27 of 285 Q19 boosters (258 remaining, matching A1 exactly), fold 3 at 0 of 285,
    with `SENTINEL_GPUS` to be narrowed to `0,1,3,6,7,8,9`.

## Lesson

**A reviewer wrote "if every pinned site has an hourly file" and the lead wrote "full stop".** The conditional was
the finding; the lead read it as a formality and closed it by assertion, in a ruling whose entire subject was a
check that had calibrated itself against its own observation. **The fix for a self-referential expectation is not a
different self-referential expectation with a firmer tone — it is an authority that pre-dates the observation and
can be shown to.** The manifest was there the whole time, six weeks older than the question.
