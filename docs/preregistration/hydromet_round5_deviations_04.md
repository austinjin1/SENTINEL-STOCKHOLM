# M6 SENTINEL-Hydro, round 5: deviations entry 04 — the v7 gates all pass, and the disclosure I was asked to
# carry is WRONG (2026-12-16)

**Written** 2026-12-16 by the M6 workstream agent (AI-assisted). Entries 01–03 are pinned and are not edited.

**Two things, and the second corrects me again.** The six `base40` gates all pass under the adopted threshold. But the
"general non-determinism" account — which M6 proposed, the lead asked to be carried into v7 as a disclosure, and
which is now embedded in six gate records — **is contradicted by the v7 re-run itself.**

---

## 1. The v7 gates: all six pass, member configuration identical on every fold

Threshold adopted by lead ruling `8de28ef452ef`: symmetric, max |Δ| ≤ 0.15 °C and RMS ≤ 0.02 °C, plus
member-configuration identity. Code-pin entry **v7** (sha256
`5bdd27175e654635d6a2f58de396a6a745b1c507d06b8b74f85990ec90e31192`, row `b5a3e57c4b02`), `sentinel2`, CPU, 4 threads.

| Fold | `temp_c_mean` max / RMS | `temp_c_7dadm` max / RMS | Member fields | Config | Gate |
|---|---|---|---|---|---|
| R1_northeast | 0.0261679 / 0.000953 | 0 / 0 | 17 | identical | **PASS** |
| R2_southeast | 0 / 0 | 0.0570259 / 0.013895 | 17 | identical | **PASS** |
| R3_midwest_greatlakes | 0.110889 / 0.007591 | 0 / 0 | 17 | identical | **PASS** |
| R4_plains_texas | 0 / 0 | 0 / 0 | 17 | identical | **PASS** |
| R5_southwest_basin | 0.0925627 / 0.004870 | 0 / 0 | 17 | identical | **PASS** |
| R6_pacific | 0 / 0 | 0 / 0 | 17 | identical | **PASS** |

**6 of 6 pass; 17 member fields compared per fold; every one identical to round-3 G1c's candidate records.** The
calibration has now been exercised against the distribution it was calibrated on, which the lead required rather than
accepted as an offer. The pre-adoption records are preserved alongside as `gate_repro_v6_threshold.json`.

## 2. **CORRECTION: the differences are deterministic, not run-to-run non-determinism**

The v7 run is the second independent execution of this path in `sentinel2`. Comparing it with the pre-adoption run,
fold by fold and endpoint by endpoint:

| Fold | endpoint | first run | v7 run | identical |
|---|---|---|---|---|
| R1_northeast | tw | 0.0261678696 | 0.0261678696 | yes |
| R2_southeast | d7 | 0.0570259094 | 0.0570259094 | yes |
| R3_midwest_greatlakes | tw | 0.110889196 | 0.110889196 | yes |
| R5_southwest_basin | tw | 0.0925626755 | 0.0925626755 | yes |
| R4, R6 (both endpoints), and every zero above | | 0 | 0 | yes |

**Two independent runs agree exactly, to every digit recorded, on all six folds and both endpoints.**

**So the path is deterministic within this environment, and the differences against round-3's stored predictions are
a fixed, reproducible offset — not noise.** The per-fold pattern (`temp_c_mean` affected in R1, R3, R5;
`temp_c_7dadm` in R2; neither in R4, R6) is therefore not random: it is a stable property of *this code path versus
that stored artefact*, and it will reproduce on every future run here.

### What is now established, and what is not

**Established.** The differences are not run-to-run non-determinism. The member configuration is identical on all six
folds across 17 fields, so the *recipe* is unchanged. Round 4's weighted-grab-rows hypothesis remains contradicted —
the weighted member's endpoint reproduces bit-exactly in five folds of six.

**NOT established: the cause.** Candidates, none confirmed:

* a library or interpreter version difference between now and when round 3 ran (2026-12-07/08) — LightGBM's
  histogram construction is sensitive to version and to thread count;
* a platform or threading difference;
* a genuine but benign difference in the code path that the 17 member fields do not capture.

**And the record cannot settle it, which is its own finding:** no round-3 or round-4 run record pins the interpreter
or library versions. `configs/live/sentinel2-live.pip-freeze.txt` records `lightgbm==4.7.0` for the live environment,
matching `sentinel2` today, but nothing records what was installed when round 3 fitted these members. **The
environment hypothesis can be neither confirmed nor refuted from the record.** M6 recommends that round-5 runs record
their interpreter and key library versions in `info.json` from v8 onward, so a future round is not in this position.

### Why this is a better account than the one it replaces

Round 4 said: weighted rows. M6 said: general non-determinism, no explanation to be had. Both were inferences from a
single observation each. The measured position is narrower and more useful: **deterministic within an environment,
reproducible, cause unidentified, recipe verified unchanged.** It also strengthens the gate — since the path is
deterministic here, any *future* difference in the same environment is a real code change rather than noise, and the
tolerance is absorbing only the fixed cross-artefact offset.

### What this does and does not change

* **The threshold stands.** It was calibrated from measurement, and all six folds pass with margin. Whether the
  offset is noise or a fixed difference does not change the numbers it must bound, and the separation argument
  (33.2× / 32.7×) is unaffected.
* **The gate results stand.** 6 of 6 pass; configurations identical.
* **Round 4's verdict stands**, for the reasons in entry 02 §3, none of which depended on the mechanism.
* **Six v7 gate records carry the wrong disclosure text.** Their numbers and verdicts are correct; the embedded
  `nondeterminism_disclosure` string asserts generality that the re-run contradicts. **This entry supersedes that
  string**, and the corrected text goes into v8.
* **M6 has NOT re-run the six fits to fix a string.** That would cost about 4 CPU-h for no evidential gain, and the
  records' numbers are what the gate turns on. If the lead would rather the records carry corrected text in place,
  say so and they will be re-run.

---

## 3. D-5. Code-pin entry v8 pinned a script that could not run

**What happened.** The edit that corrected the disclosure string sliced the source from the old constant to the next
`def`, which also deleted `EXTRA`, `SUBSET` and `CONFIGS` — the expanded attribute sets and the `--config` choices.
Entry **v8** (sha256 `004d9ba7…`, row `71a4e8a80af9`) was then written and registered over that file. **The sha256
matched perfectly and the script raised `NameError: name 'CONFIGS' is not defined` on its first line of argument
parsing.** Only launching it found out.

**A pin records identity, not runnability**, and nothing in the procedure tested the second. That is the gap.

**Remediated.** `scripts/data/hydromet_r5_code_pins.py` now **imports every round-5 module and script** before
writing an entry and refuses to write one that pins a file which does not import. Package modules are imported by
dotted name and scripts by file path, because exec'ing a package module from its path breaks its relative imports and
reported a false failure on the first attempt. Both controls were exercised:

* positive — the clean tree reports `import smoke check: 12 round-5 file(s) import cleanly`;
* negative — appending `BROKEN = UNDEFINED_NAME` to the arm produces
  `refusing to write an entry pinning file(s) that do not import: ... NameError: name 'UNDEFINED_NAME' is not
  defined`.

The check and its per-file result are recorded in the entry body (`import_smoke`). Constants restored; entry **v9**
(sha256 `133ed05f08aa99a654a803eaa734a792950945987b507681ce0dc6bb5f193bf2`, row `74f2e8a25f1d`) supersedes v8.
**v8 should be treated as void:** it pins a file state that cannot execute.

## 4. D-6. M6 reported an equivalence check as confirmed before it had run

**What happened.** To close the provenance gap between gates run under v7 and an arm running under v8/v9, M6 re-ran
the R3 gate and then compared `gate_repro.json` with the copy `gate_repro_v7.json`, reporting "the disclosure/env
edits changed no prediction: True".

**That comparison was vacuous.** `gate_repro_v7.json` was a `cp` of `gate_repro.json`, and the re-run had not yet
written anything — the watcher had been keyed on a wrapper PID rather than the Python process, so it returned
immediately. The two files were the same file. The check compared an artefact with its own copy and could not have
returned anything but `True`.

**Caught by** the absence of the expected log lines and by `info.json` still carrying the superseded
`nondeterminism_disclosure` key instead of `refit_offset_disclosure`, then confirmed on file mtimes: the artefacts
dated from the v7 run, and the v9 process was still executing.

**The lesson, which is the third instance of the same root cause tonight:** a watcher keyed on a process identifier
can report completion that never happened, and a comparison against a copy of the thing being tested cannot fail.
**Waits are now keyed on the artefact's modification time, and an equivalence check must verify that the artefact was
rewritten before its values are compared.** The real result is in §5.

## 5. The v9 equivalence check, properly run

Reported in the covering message with the artefact-rewrite confirmation that §4 lacked.

---

## Records

| Item | Location |
|---|---|
| This entry | `docs/preregistration/hydromet_round5_deviations_04.md`, 0664 |
| Six v7 gate records | `$RUNS/hydromet/round5/loro/base40/<fold>/s0/gate_repro.json` |
| Six pre-adoption records | `$RUNS/hydromet/round5/loro/base40/<fold>/s0/gate_repro_v6_threshold.json` |
| Calibration | `$RUNS/hydromet/round5/diag/r5_gate_calibration.json`, sha256 `51e351db4f4c2bbf6561e25845ce2c702e8f02e740e1ad9286e72443cefbcfba` |
| Code-pin entry v7 | sha256 `5bdd27175e654635d6a2f58de396a6a745b1c507d06b8b74f85990ec90e31192`, row `b5a3e57c4b02` |
| Code-pin entry v8 | **VOID** - pins a non-importable file; row `71a4e8a80af9` |
| Code-pin entry v9 | sha256 `133ed05f08aa99a654a803eaa734a792950945987b507681ce0dc6bb5f193bf2`, row `74f2e8a25f1d` |
| Lead rulings | `8de28ef452ef` (threshold), `60fe3a07250a` (evidence first), `e8c2c99778e4` (erratum), `3c3be2d39ad5` (01) |
