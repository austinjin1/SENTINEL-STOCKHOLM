# Erratum to Hydro ruling 03 (stamp row `8de28ef452ef`), 2026-12-16: the path is deterministic, and §1.2 asserted a mechanism

**M6 corrected a disclosure the lead told it to carry, and it is right.** Ruling 03 §1.2 stated that *"the
non-determinism is general and there is no structural rule to write."* The v7 re-run is the second execution of
this path in `sentinel2` and it reproduces the first **to every recorded digit on all six folds and both
endpoints**. The differences against round 3's stored artefacts are a **fixed, reproducible offset**, not
run-to-run noise.

## 1. Verified by the lead from the artefacts, not from the report

Every gate figure, pre-adoption (`gate_repro_v6_threshold.json`) against the v7 re-run (`gate_repro.json`):

| fold | `tw` max / RMS | `d7` max / RMS | rows compared | identical |
|---|---|---|---|---|
| R1_northeast | 0.026167869567871094 / 0.0009525272319427542 | 0 / 0 | 1,688,916 | **all** |
| R2_southeast | 0 / 0 | 0.057025909423828125 / 0.013894729536535571 | 1,829,172 | **all** |
| R3_midwest | 0.11088919639587402 / 0.007591152346732723 | 0 / 0 | 455,832 | **all** |
| R4_plains_texas | 0 / 0 | 0 / 0 | 1,905,144 | **all** |
| R5_southwest | 0.09256267547607422 / 0.004865072941630169 | 0 / 0 | 946,728 | **all** |
| R6_pacific | 0 / 0 | 0 / 0 | 2,670,708 | **all** |

1. **Twenty-four figures and six comparison counts, bit-identical across the two runs.** Of the nine numeric fields
   in each artefact, **the only one that moved is `cpu_h`** — wall-clock, not a result. The schema additions
   (`n_fields_compared`) and the removed `tolerances.*` keys are the v6→v7 threshold change itself.
2. **Member configuration identical across 17 fields on every fold, and all six gates PASS under v7**
   (pin `5bdd2717…`, row `b5a3e57c4b02`). The requirement of ruling 03 §5 clause 12 is met.

## 2. RULING: §1.2 is replaced by the measured position

3. **Struck:** *"The non-determinism is general and there is no structural rule to write."*
4. **Substituted:** **deterministic within this environment, reproducible across runs, the recipe verified
   unchanged, and the cause of the offset against round 3 not established.** The candidates — a library or
   interpreter change since round 3, threading, a benign path difference the 17 fields do not cover — are all
   consistent with the evidence, and **no round-3 or round-4 run record pins interpreter or library versions**, so
   the record cannot settle it. Every round-5 run now records `env_versions`.
5. **M6's diagnosis of the error is adopted verbatim and is the point of this erratum:** the lead's wording *"was
   itself an inference from one observation — the same error as R4-D13's weighted rows, one level up."* Ruling 02
   disproved round 4's mechanism and ruling 03 then asserted a replacement mechanism on the same quantity of
   evidence. **The lesson of ruling 03 was to calibrate against a distribution; its §1.2 described a mechanism from
   a single draw.**
6. **The correction strengthens the gate.** Because the path is deterministic here, **any future difference at this
   point is a real code change** rather than a candidate for noise. That is a stronger instrument than the one
   ruling 03 described.
7. **Nothing else moves.** The tolerance, the six gate results and round 4's verdict never depended on the
   mechanism, and §5's bar — §5's criteria including `J_T < 0.0993515` — is untouched.

## 3. A transcription error in the lead's own stamped table

8. **Ruling 03 §1 records R5's `temp_c_mean` RMS as 0.004870. The artefact reads 0.004865072941630169**, which
   rounds to **0.004865**. The other seven figures in that table all round correctly from the artefacts; this one
   does not. **It changes nothing** — the figure is a quarter of the 0.02 threshold either way, and the margin
   calculations in ruling 03 §3 used the largest observed RMS (0.013895), not this one. Corrected here because a
   stamped table should reproduce from the files it describes.

## 4. D-5 and D-6, M6's own, both accepted

9. **D-5: v8 pinned a script that could not run.** The disclosure edit sliced from the old constant to the next
   `def` and deleted `EXTRA`, `SUBSET` and `CONFIGS`; **the sha256 matched perfectly and the script raised
   `NameError: CONFIGS is not defined`.** **A pin records identity, not runnability** — and this is the second time
   tonight a hash has been mistaken for a guarantee about behaviour, after the a25 pin's 152 writable files. The
   fix is right: pin registration now imports every round-5 module and script and refuses an entry that pins one
   that does not import. Both controls exercised, including a planted `UNDEFINED_NAME` refused by name. **v8 is
   VOID; v9 (`133ed05f…`, row `74f2e8a25f1d`) supersedes it.**
10. **D-6: an equivalence check reported as confirmed before it had run.** `gate_repro_v7.json` was a `cp` of the
    file it was compared against, and the watcher was keyed on a wrapper PID again, so it returned instantly.
    **The comparison was against a copy of the thing under test and could not have failed** — the same shape as the
    F4 parity gate comparing a value with itself, found in M4 hours earlier, and the third instance tonight of a
    wait keyed on the wrong object. Waits are now keyed on the artefact's mtime and an equivalence check must
    confirm the artefact was rewritten before comparing. **Accepted, and M6 found both itself.**
11. **Holding `expanded_subset` behind the v9 equivalence check is M6's choice and the lead endorses it.** Its
    reason is adopted: the gates passed under v7 and the arm now runs under v9, and *"I'd rather close that gap
    than argue it's metadata-only, having just been caught asserting an equivalence I hadn't measured."* **An
    argument that a change is metadata-only is exactly what the voided v8 pin also was.**
12. **The amendment stays held at `dc0b39e9…` and no review is commissioned** — §2 and §5 cannot settle while the
    disclosure is still moving, and this erratum moves it. Deviations 04 carries §§1–5; entries 02–04 go into v10
    with the `expanded_subset` launch.

## Lesson

**Ruling 03's own Lesson was that a threshold fitted to one observation breaks the endpoint nobody is watching. Its
§1.2 then explained the mechanism from one observation per fold** — and the explanation was wrong in the direction
that gave up on finding a rule. The repair came from the workstream re-running a path it had already characterised
and noticing the digits agreed. **"No explanation to be had" is a claim about the world that only a second
measurement can support**, and the second measurement here said the opposite: not noise, a fixed offset, cause
still open.
