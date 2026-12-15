# Cross-workstream lead determination: the TabPFN environments, a licensing flag, and where a freeze verifier may live (2026-12-15)

Two findings from M6, both correcting the lead. **The TabPFN record is corrected for the third time tonight**, and
**the glob-enumeration ruling cannot be implemented where the defect is.**

## 1. CORRECTION (third iteration): the quarantine rests on an sklearn incompatibility, not on absence

The lead's earlier correction (row `6ccf1b4a232f`) replaced "the package is not installed" with "tabpfn 2.2.1 **is**
installed in the project environment". **Both statements were measured at the wrong granularity.** M6 measured all
13 conda environments:

| environment | `tabpfn` |
|---|---|
| `base` — where **both M6 and the lead** wrongly measured | absent |
| **`sentinel2`** — the project environment | **files PRESENT; import RAISES** `ImportError: cannot import name '_is_pandas_df' from 'sklearn.utils.validation'` |
| **`sentinel2-live`** | same |
| **`tabpfn_r3`** | **present and importing cleanly — tabpfn 10.2.0** |

1. **The lead's `find_spec` probe answered a different question than the lead asked of it.** `find_spec` reports
   that the package *files* resolve; it does not import. So "INSTALLED" was true of the filesystem and silent about
   whether the code can run. **Neither "absent" nor "installed" was the right description; the right one is
   "present and currently unimportable".**
2. **The consequence is that the quarantine is weaker than either report implied.** In `sentinel2` the import fails
   only because that environment's scikit-learn is newer than the `--no-deps` build expects — a fact `pyproject.toml`
   itself recorded. **An sklearn pin change re-arms every quarantined path silently**, with no code change, no
   review and no signal.
3. **Removing the dependency declarations uninstalls nothing.** Tonight's removal prevents a *future* install; it
   does nothing about three environments that already carry the package. That remains worth having and is not
   withdrawn — but it is not the protection the commit message implied.
4. **The protection that actually holds is still the code guards** — the raise at `fit_predict`, the swapped B2
   member, the pool exclusion, and the repo-wide AST test — because those are indifferent to what is installed.
   **That claim is now load-bearing rather than belt-and-braces**, and it is the reason no stop-work follows.
5. **The guard test now probes every environment and reports presence and importability separately**, which is the
   right instrument: **presence is the quarantine's surface; importability is today's accident.**

## 2. A LICENSING FLAG, raised for the project owner and not resolved here

6. **`tabpfn_r3` carries tabpfn 10.2.0, importing cleanly.** `requirements-v2.txt` pinned **2.2.1** with the comment
   "v2.5+ is **non-commercial** — do not use". So an environment on this machine holds a version the project's own
   notes exclude on **licence** grounds, not merely under the no-TabPFN ruling.
7. **This is referred to the project owner, not decided by the lead.** It is a licensing question about software
   installed outside the repository, where no code scan reaches it, and **uninstalling it touches M3, M4, M5 and
   M7**. The lead does not uninstall packages from shared environments on a workstream's report, and an agent's
   finding is not an instruction to act. **Recorded, flagged, unactioned.**
8. **Nothing uses it.** No round-3 or round-4 route reaches TabPFN in any environment: the guards refuse by name
   before any import is attempted, and `tabpfn_r3` is reached by no current code path.

## 3. RULING: a freeze verifier may not live inside the set it verifies

M6 implemented the enumeration ruling (row `e8c2c99778e4`) and found it cannot be implemented where the defect is.

9. **`guard.py` is itself one of the 46 enumerated files.** Editing it changes an enumerated file's bytes, so the
   enumeration stops reproducing `5bd7d329…` — **destroying the only proof that still works** in the act of
   repairing the verification routine.
10. **This is general, and M6 measured it: all seven verifiers sit inside their own freeze globs** — hydromet,
    orbit, lite, microbe, microbe_ea, orbit_v2, orbit_v3. **No workstream can implement the ruling in place, and one
    that tries will break its own freeze while believing it is repairing verification.** The lead's ruling, as
    written, instructed seven workstreams to do exactly that.
11. **RULED: the verifier lives outside every frozen set, and `guard.py` is not edited.** M6's
    `sentinel/hydromet_sota/r5/freeze_verify.py` is **adopted as the project's verifier**, written
    workstream-agnostically so the other six need not each write one — `verify_by_enumeration()`,
    `expansion_divergence()`, `report()`, with 8 tests whose **positive controls prove verification can fail** (a
    modified file fails; a deleted file fails and is named) and whose **negative control proves an added file does
    not disturb it**.
12. **Its output is the form the ruling asked for**, with the divergence as a finding rather than a failure:
    `VERIFIED by enumeration; glob expansion diverges (finding only) — 46 enumerated, recomputed == recorded, 0
    missing | 46 → 94 expanded, 48 added, 0 gone.`
13. **A rule that can only be obeyed by breaking what it protects is not a rule.** The lead wrote one and seven
    workstreams would have inherited it. The repair is placement, not wording.

## 4. D-3 accepted: D1–D4 ran in the wrong environment

14. **Accepted as a disclosed deviation.** D1–D4 ran in `base` rather than `sentinel2`, surfacing only when the arm
    died on `ModuleNotFoundError: lightgbm`. **The records stand on measurement rather than on assurance**: D1
    reproduced all nine K2 `J_T` values to 1e-9 and D4 reproduced D3 to **16 significant figures** — agreement a
    cross-environment numerics difference would have broken. Everything from the arm onward runs under `sentinel2`.
15. **The reproduce-before-you-report rule is what makes this survivable**, and it is now built in rather than
    remembered: `--config base40` **is** the gate, it must reproduce round-3 G1c, a failing gate writes its
    comparison and exits **without writing predictions**, and `expanded` **refuses to start** without a passing gate
    for its own fold.
16. **The budget rises to about 5 GPU-h and 95–130 CPU-h**, roughly treble the first figure, and M6 names it
    correctly as **the direct cost of the X-KNN misreading** — a cost the lead shares, having repeated that
    misreading into a stamped ruling.
17. **The amendment is at `dc0b39e9189daf986d842f1374e611c16aeb7087ad2732584dc579d68794de96` and is NOT stable.**
    No review is commissioned. M6 asked to hold until the R3 gate result lands and until the environment question is
    ruled; the first is now imminent and the second is ruled above, so **D-3's final wording may still move.**

## Lesson

**The lead has now corrected the same fact three times** — absent, then installed, then present-but-unimportable —
and each correction was a finer-grained measurement of the same question. The error was never arithmetic; it was
asking a probe for a verdict it does not give. `find_spec` answers "do the files resolve", not "can this run", and
the lead read the second from the first.

And the ruling fault is worse than a wrong number: **a rule whose only compliant implementation destroys the
evidence it protects.** It survived writing, stamping and transmission to seven workstreams, and was caught by the
one that tried to obey it.
