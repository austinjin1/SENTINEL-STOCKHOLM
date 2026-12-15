# Erratum to Hydro round-5 lead ruling 01 (stamp row `3c3be2d39ad5`), and a ruling on glob-expanded freeze verification — 2026-12-15

## 1. ERRATUM: X-KNN is a fitted LightGBM arm, not a lookup table

Ruling 01 §1 item 3 states, as the lead's own summary of round 4: "**that X-KNN, a lookup table, beat all nine arms
is the same fact stated embarrassingly**". **X-KNN is not a lookup table.** It is a **fitted LightGBM arm** — the
frozen G1c recipe with donor climatology appended as *input channels* (`pigbm.py`: "instead of a1's series";
`info.json`: 92 columns, 3.02 CPU-h per fold).

1. **The claim is withdrawn**, and with it the inference the lead drew from it: *"a lookup beat the field, therefore
   the estimator is not what binds."* **A real lookup scores 0.253608 — about 2.5× worse than X-KNN's registered
   0.10282337813362369.** The tree does a great deal of work.
2. **The error's path is worth recording.** M6 inferred the mechanism from the closing record's one-line gloss
   without reading the trainer, wrote it that way in its report, and **the lead repeated it into a stamped ruling
   without reading the trainer either.** Two parties, one unread file. This is the same fault as the lead's
   interpreter measurement and its glob-subset count, in its purest form: **a summary was treated as a description
   of the thing it summarises.**
3. **How it was caught is the part to keep.** The X-KNN-S script asserts it must reproduce the registered
   `0.10282337813362369` to 1e-9 before writing anything. It produced **0.253608** and **refused to write**. The
   stage caught a misreading in a stamped lead ruling by refusing to proceed — which is exactly what a
   reproduce-before-you-report guard is for, and it is the first time tonight that an instrument caught the lead
   rather than a reviewer catching it.

**What survives, unaffected:**

4. **X-KNN beating all nine arms stands** — it is a registry fact and was never in question.
5. **A1 versus X-KNN at 0.083 % is now BETTER founded, not worse.** Both are the same architecture; the contrast is
   physics-derived inputs against observation-derived inputs, so it is **architecture-matched**, which is a cleaner
   comparison than the lead's wrong framing allowed.
6. **§1's decomposition is untouched**: 77–82 % of MSE as per-site offset plus seasonal cycle, the residual at
   84–91 % common-mode across four unrelated families, H-B, **H-C's oracle bound at 0.0993515 against 0.09894224**,
   the 7-DADMax mechanism, and D3/D4's +12–14 %. All of it comes from the registry or from within-arm comparisons,
   none of it from the lookup gloss. **The ruling's central finding — that round 4's family is closed by an oracle
   bound — is unaffected.**
7. **Consequence accepted: X-KNN-S must be fitted**, at about 3.0 CPU-h per fold, so D4's budget rises. §2.10 records
   it and the lookup figures are correction evidence only, not carried forward.

## 2. M6 had already committed M3's error, found it by applying the new condition retroactively

`sentinel/models/hydromet/guard.py` declares `FROZEN_GLOBS` including **`scripts/eval/hydromet_*.py`**, with the
comment "Globs are expanded at hash time, so an added file also changes the hash." **All four of M6's D1–D4 scripts
matched it.**

| | `hydromet.guard.scoring_code_sha256()` | frozen files |
|---|---|---|
| before | `61a360336fd86977…` | 98 |
| after moving to `scripts/eval/hydromet_r5/` | `c65abc5129809aaa…` | 94 |

8. **Fully reverted and verified**: the post-move value equals the hash M6 computed independently with the four
   excluded, all four file sha256s are unchanged by the move so pins v1/v2 still identify the exact bytes, and **of
   eleven reachable scoring functions exactly one ever moved** — no other workstream was touched.
9. **The remedy generalises properly.** `sentinel/hydromet_sota/r5/freeze_globs.py` **discovers** all 54 globs across
   11 sources by reading each module's attribute rather than copying a list, and tests each path against each glob
   individually; `tests/test_hydromet_r5_freeze_isolation.py` passes 12, with positive controls **including M3's
   actual incident path**. A checker that discovers its own population is the right answer to a night of
   hand-copied lists.
10. **M6 applied the condition retroactively to files it had created before the condition existed.** It was told the
    rule applied going forward and checked backwards anyway. That is why its breach is closed and M3's was found by
    a reviewer.

## 3. RULING: a freeze is verified against its recorded enumeration, not against a re-expansion of its globs

M6 reports a **pre-existing** defect, not of its making and not remedied by it: `load_freeze(check_code=True)`
**raises right now** for M6 and has since round 3, because **48 round-3/4 development scripts landed inside the
globs**. But **0 modified and 0 missing** — hashing the freeze's own **46-file enumeration** reproduces
`5bd7d329…` exactly, so the spent v1 look can still prove it was scored by the code it names.

11. **RULED, and M6's option (1) is adopted: verification hashes the freeze's recorded enumeration, not a fresh
    expansion of the globs.** The enumeration is the authoritative record of what was actually hashed at freeze
    time. A glob is a *convenience for building* that list; re-expanding it at verification time asks a changing
    tree what the frozen set was, which is a question only the record can answer.
12. **This is the night's recurring fault in its most consequential form.** Re-expanding globs to verify a freeze is
    re-deriving a population instead of reading the recorded one — the same error as the lead's glob-subset count,
    M3's quoted-glob check, Biota's unscoped `ROW_RE`, and Microbe's scorer trusting a filename stem. **The
    authoritative set is the one that was written down, and membership is a lookup against it.**
13. **It changes no frozen number and no existing path**, which is why it is the right remedy. **Moving 48 files
    would break round-4 pins v1 to v10, all 0444**, and would move hashes to fix a verification routine — the cure
    causing the disease.
14. **This is cross-workstream, not Hydro's alone.** Every `check_code=True` path that expands globs at verification
    time carries the same defect. Each workstream verifies against its freeze's recorded enumeration, and any
    divergence between the enumeration and a fresh expansion is **reported as a finding rather than raised as a
    failure** — the divergence is information about the tree, not evidence about the freeze.
15. **The glob comment in `guard.py` stays exactly as it is.** "Globs are expanded at hash time, so an added file
    also changes the hash" is **true of hashing** and is the warning that makes the hazard visible. It is the
    *verification* path that must stop expanding, not the documentation of why expansion is dangerous.

## 4. The review is NOT commissioned yet, at M6's request and on the lead's agreement

16. The amendment is now at `0df53f22e74dda1e552cbf8595407821b25bc2f1cd05c3a4ad839af4a519587e`, 0664, unstamped —
    the hash in ruling 01 has moved, because §2.10 and the §1.4 corrections had to land. **M6 asked that the review
    wait because X-KNN-S's cost and construction changed materially and a correction that reached a stamped ruling
    should propagate before a reviewer reads it. Agreed.** Reviewing a draft whose arms may change is how three
    worthless reviews happened on this project today.
17. **M6's reproduce-before-you-report rule is adopted for the remaining stages and generalised.** The full arm must
    reproduce `x_abl_repro`/G1c, and X-KNN-S must reproduce `0.102823`, **before either reports a new number**. It
    is the rule that caught the lead's error, and building it in beats discovering a second misreading at a gate.

## Lesson

**The lead repeated a one-line gloss into a stamped ruling without opening the file it described**, and used it to
draw a conclusion about what binds the problem. An instrument built to reproduce an old number before trusting a new
one caught it. **A summary is a claim about a thing, not the thing** — and the only defence that worked tonight was
a check that refuses to proceed until it has reproduced what it was told.
