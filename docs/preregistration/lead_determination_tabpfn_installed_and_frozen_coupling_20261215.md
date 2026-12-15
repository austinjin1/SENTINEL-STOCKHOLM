# Cross-workstream lead determination: TabPFN **is** installed, and `tabpfn_model.py` must not be deleted (2026-12-15)

Two corrections and one protective ruling, all arising from M3's measurement of its own environment. **Both
corrections are the lead's**, and one of them is in a stamped commit message and in a report to the project owner.

## 1. CORRECTION: TabPFN 2.2.1 is installed in the environment the runners use

The repo-wide guard `tests/test_no_tabpfn_repo_wide.py` carried, in its own `xfail` reason, the claim that the
package is "**NOT currently installed**, which is the only reason those paths cannot run today". The lead repeated
that claim in the commit removing the dependency declarations and in its report to the project owner.

**It is false.** Measured:

| interpreter | version | `tabpfn` |
|---|---|---|
| `/home/bcheng/miniconda3/bin/python3` (what the lead measured) | 3.13.2 | **not installed** |
| `/home/bcheng/miniconda3/envs/sentinel2/bin/python` (**what every runner uses**) | 3.11.17 | **INSTALLED — 2.2.1**, with `tabpfn-common-utils` 0.2.23 |

1. **The lead measured the wrong interpreter** — the base conda python rather than the project environment — and
   reported the result as a property of the project. That is the seventh instance tonight of measuring one
   population and reporting it as another, and the first that reached the project owner as a factual claim.
2. **What this changes.** Removing `tabpfn==2.2.1` from `pyproject.toml` and `requirements-v2.txt` was correct and
   stands: it prevents a future `pip install -e .` re-arming the paths in a fresh environment and it records the
   prohibition where an installer looks. **But it disarmed nothing in this environment**, and the sentence "the
   absence of the package is the only reason those paths cannot run" must not be repeated.
3. **The actual protection is the code guards, and they are real**: `bioassess/fdev.py` raises
   `ValueError` on any model name containing `tabpfn` at the single `fit_predict` entry point; `MEMBERS_B2` was
   swapped off `b2_tabpfn_zs`; the candidate pool excludes the name; and the repo-wide AST test asserts that no
   unquarantined module imports the package, with a positive control. **Those hold whether or not the package is
   present.** The guard tests are the quarantine; the uninstalled state never was.
4. **The `xfail` reason's claim is superseded by this determination.** The marker itself was correctly deleted when
   the declarations went, and the test passes 6 of 6 unmarked; only its historical justification was wrong.

## 2. The coupling M3 found, which the declaration removal makes *more* dangerous, not less

`sentinel/models/chemtox/tabpfn_model.py` is inside **both** frozen scoring-code manifests — the **spent** NEON look
(68 files) and the **held** England look (57 files) — **by contents**, entering through the import closure and not
through any of the seven globs (M3 measured: `matched by any of 7 globs: False`).

5. **Any edit to that file moves the scoring hash of two looks in a workstream that does not own it.** One is spent
   and unrepeatable; the other is held unread. Making the module inert at runtime does nothing about this, because
   the manifest hashes **file contents**, not behaviour.
6. **M3's inference is correct and uncomfortable: the removal may have raised the risk.** The file is now dead code
   under a no-TabPFN ruling, which is exactly the kind of file a workstream deletes while tidying up — and the lead
   has just removed its dependency declaration, which reads like permission to finish the job. **The same mechanism
   as tonight's freeze incident, in a different workstream, and it would break a spent look without anyone touching
   microbe.**

## Ruling

7. **`sentinel/models/chemtox/tabpfn_model.py` is NOT to be deleted, moved, renamed or edited by any workstream.**
   Not as cleanup, not as part of the TabPFN removal, not incidentally. It is dead code that two frozen manifests
   depend on by content hash, and that is a reason to keep it exactly as it is.
8. **The protection is a test, not this document.** A guard asserts the file exists at its manifest content hash and
   is a member of both frozen sets, and **fails loudly on deletion or modification**, with a positive control that
   plants a modified copy and confirms the check fires. It lives beside the repo-wide no-TabPFN test, because that
   is where someone tidying TabPFN up will be reading. **M4 owns the file; M3 owns the manifests; the lead owns the
   ruling — so the test is written by M3, whose looks are at risk, and not by the file's owner.**
9. **The file is NOT edited to carry a warning comment.** The obvious protection — a "do not delete" note at the top
   — would itself move both hashes. **The protection for a file whose contents are pinned cannot live in the file.**
10. **The coupling still gets its own entry**, as previously ruled, once Microbe's measurement programme is settled.
    This determination is protective and interim; it does not resolve whether a frozen manifest should reach into
    another workstream's module at all.
11. **`sentinel/models/microbe_ea/tabpfn_pin.py` needs no action.** M3 measured it in **neither** frozen set, so it
    cannot reach either scoring hash. The chemtox file is the only TabPFN-importing file inside either manifest.

## 3. What M3 verified, and why the dependency change was structurally safe

12. **The spent look's hash did not move when the declarations were removed**, confirmed after the change: NEON
    `20343b04c74f4d55…` equal to both `TEST_LOOK.json` and `FREEZE_microbe.json`, the frozen set equal to the
    stamped 68-file manifest **as a set**, England `6f2c66da…`. The lead's undertaking that a spent look's hash
    would not change twice in one day held.
13. **The reason is structural and M3 measured it rather than assuming it:** `testlook._imports` builds the closure
    with **`ast.parse`** — static analysis of import statements — and `scoring_code_sha256` hashes file *contents*.
    Neither manifest file is in the set, and the closure never imports them, so removing a declaration, or
    uninstalling the package outright, cannot move the hash. **A manifest built by static analysis is indifferent to
    what is installed**, which is the same property that makes the guard tests the real quarantine.

## Lesson

M3's generalisation is adopted, and it is the best statement of the day's recurring fault:

> A string was treated as evidence of membership in a set, when membership was a question only a lookup could
> answer. The glob check read a path and believed a sentence about it; the scorer reads a stem and believes it names
> an arm.

The lead's version of the same error was to read an interpreter and believe it was the project's. **The repair is
always a lookup against the authoritative thing, plus a planted negative that proves the lookup runs** — and the
authoritative thing for "is this installed" is the interpreter that runs the code, not the one on `PATH`.
