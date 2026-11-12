# SENTINEL-Sonde (M1) — lead rulings on the F-03 narrow re-review: F-1, F-2, F-3

Written by the campaign lead, 2026-11-12 05:37 EST (time taken from `date` run in the same command that generated
this file). This file is the ruling of record on the independent narrow re-review of the M1 architecture-v2
package. Where it differs from any message or brief, **this file wins, byte for byte**. Annex A reproduces the
brief in which these three rulings were given to the workstream, verbatim.


## 0. What was reviewed

Package: `docs/preregistration/sonde_arch_v2_deviations_v2.md`, sha256
`a534fc7517ea3ff078068a7c2ed11f2bc16c152b28be950195af61d9ce75b657`, mode 0444, 1,523 lines — all three asserted
against disk by this generator. Recomputed `code_sha256`
`cefdb32706c2cd65236b012e363ec4ad7f2cce711cf8bb83d6f11ed5b8ab3ddd`, equal to the package's own claim. Review:
`review.md` sha256 `f0ee3f324455cc3f6064b68a90c13a5ccb8e3365e4c9922bfff3c20b3053607e` and `review.json` sha256
`e887b7d7226ce8958075c82a2b76d53513e032ae3470c291cd1302eae26e5289`, verdict `stamp_with_lead_rulings`. The counts
row `757f077897e3` the review verified is present in the registry under experiment
`sonde_arch_v2/f03_blanked_inputs`. Registry scanned on the parsed `experiment` field over 82340 rows; zero
existing stamp rows for this package sha.


The review confirmed the substance of the F-03 fix: the ruled leakage path is closed on all four named routes —
the GBM fit, early-stopping and forecast tables, the network batch, the Chronos per-row omission, and both pooled
floors — with rows, labels and forecast row sets unchanged and the 42-day embargo holding. The three rulings below
concern what the fix did **not** reach, three guards that do not guard, and one claim in the package that is not
true of the text it cites.


**The single most important fact about all three: nothing has been fitted.** There are no run directories and no
fit rows. Every ruling below is therefore a pre-fit correction and not the retraction of any result. Had a fit
existed, F-1 would have required discarding it.


## 1. F-1 — the residual cross-site constant (finding F03-1): FIXED, not disclosed

**The defect.** `V2Tensors` hands the frozen tensor builder a `frozen` dict holding only `floor`
(`data_v2.py:85`), so the per-variable static standardisation `static_stats["m_<v>"]` and `["logs_<v>"]` is
computed by the frozen code (`sonde/lstm.py:155-166`) over **every** fit site-variable that has a climatology,
including those whose reference window ends inside the val block. The reviewer demonstrated the consequence rather
than arguing it: perturbing only the val-block observations inside one such window moved
`static_stats["m_do_mgl_mean"]` from (10.3156, 0.3332) to (10.5867, 0.4072), and with it site 4's standardised
static inputs on train-block fit rows, from −0.4206 to −1.0100 and from −0.1198 to −0.5227. The variable floor,
the GBM fit table, the rows and the labels were all identical in the same probe. On the real CV site set the
affected population is 101 of 1,465 site-variables with a climatology for `temp_c_mean` (6.9 %), 38 of 407 for
`do_mgl_mean` (9.3 %) and 81 of 846 for `spcond_uscm_mean` (9.6 %).


**The ruling: fix it.** The review offered the lead a choice between accepting it as disclosed — it is two scalars
per variable, and the package's own §V24 text is accurate because it names only the two floors — and fixing
`data_v2.py` with a narrow re-review. The lead orders the fix, for three reasons stated in order of weight.


First, it is the same bright line as F-03: no statistic computed over data after the issue day may enter a fit
input. The only difference between F03-1 and the leak the project has already ruled strict is magnitude, and **a
bright line that bends for a small magnitude is not a bright line.** Accepting this one would mean the project
applies its own rule to the large case and waives it for the small, which is precisely the pattern a reviewer is
entitled to read as motivated.

Second, the contamination runs into model **selection**. The val block is what selects; a val-block statistic
inside a training input makes the val score optimistic in a way no later check recovers. Of all the places a small
leak could sit, this is the one that matters most.

Third, the fix is cheap and the disclosure is not. The repair is confined to `data_v2.py` plus a narrow re-review;
the alternative would put a live leakage caveat into the methods section of the paper for the sake of avoiding a
few hours of work.


Conditions, all binding:

(a) The fix goes in `data_v2.py`. `sonde/lstm.py` is code-pinned and is **not** to be edited. The intended
mechanism is the one already used for `floor`: `data_v2.py` computes the statistics and passes them through the
`frozen` dict, which the frozen code consumes. **If the frozen code does not already honour a
`frozen["static_stats"]` extension point, the workstream stops and reports before editing anything.** The lead has
previously issued a ruling that would have rewritten a code-pinned file and had to correct it; that error is not
repeated by pretending an extension point exists.

(b) The statistics are restricted to fit site-variables whose reference window ends in the train block, reusing
the existing predicate `window_ends_in_train_block` (`prep.py:274-283`). No second predicate with the same meaning
is to be written.

(c) Excluding a site-variable from the **pooled** standardisation is not the same as blanking that site-variable's
own inputs, and the code and the report must keep the two apart. A site whose own window ends in the val block
already has its statics blanked on train-block rows, so it must not define the scale either; but excluding it from
the pooled statistics must not alter any other site's blanking.

(d) The comment at `data_v2.py:83-84` asserts that no val-block observation enters a cross-site constant. The
review established that this is false. It is corrected, and the corrected comment states what is actually
guaranteed and by which predicate. **A false comment in the code is a defect in its own right**, independent of
which option had been chosen.

(e) A regression test built from the reviewer's own probe: perturb only val-block observations inside a val-block-
ending window and assert that `static_stats` and every standardised static input on train-block fit rows are
unchanged. The test must fail against the unfixed code and pass after the fix, and both must be demonstrated with
quoted output. The reviewer's probe becomes the guard.

(f) A dated follow-up entry records that the F-03 fix closed four paths and left one, that the residual was found
by independent review, and that it was fixed before any fit. **No write-up may state that the leakage path is
closed without naming F03-1 and its fix.** The existing 0444 package is not edited; a new dated file is added and
the lead pins it.


## 2. F-2 — three guards that do not guard (finding F03-2): tests before the first fit

The review reports that 18 mutations mutations survive the whole suite. Three of them matter: the in-path blanking
of the GBM fit, early-stopping and forecast tables is not protected — blanking a copy passes the test that is
supposed to catch it; the hourly-channel blanking is untested, because `hourly=False` everywhere in the suite; and
the Chronos reassembly order within a group is untested. The code itself is correct by reading and by probe. This
is a defect in the guards, not in the behaviour.


**Ruling: the three tests are written before the first fit, not deferred to a later dated deviation.** The lead
has today ruled, project-wide and in the SENTINEL-Orbit gate rulings (G-05), that a guard which passes its own
mutant is not a guard. The same standard applies here on the same day; deferring these would make that ruling a
statement about one workstream rather than a rule. For each of the three: the test, the mutant the current suite
misses, and that mutant failing the new test. At least one test path runs with `hourly=True`.


## 3. F-3 — the package's §8 overstates (finding F03-3): recorded, not blessed

§8 of the package claims that V12b carries the F-06 and F-09 corrections. The review found V12b's lines 455 and
457 — the sentences those corrections would have changed — unchanged, so the claim is not true of the V12b text.
F-07 and the five untested GPU behaviours **are** corrected.


**Ruling.** The correct readings are recorded here and in the dated follow-up: V12b corrects F-07 and the five GPU
behaviours; it does **not** correct F-06 or F-09. The stamp of the package does not bless the overstatement, and
this file is the place a reader finds that out. The 0444 package is not edited. If F-06 and F-09 still need
correcting in substance, the workstream says so and proposes how, and changes nothing about them without a further
ruling.


## 4. What this file releases, and what it does not

The package is stamped as written, byte for byte, at the sha256 recorded in §0, together with these three rulings.
**No fit is released.** The first M1 fit waits on: the F-1 fix and its narrow re-review, the three F-2 tests with
their mutants demonstrated, and the dated follow-up entry pinned by the lead. The live guard remains unstamped. No
GPU work is authorised by this file; any such job needs an explicit permitted-card list and a memory figure under
campaign rule 7.


## Annex A — the lead's brief to the workstream, verbatim

```text
LEAD RULING F-1 (on finding F03-1): FIX IT. Do not accept it as disclosed.

The defect: `V2Tensors` passes only `floor` in the `frozen` dict (`data_v2.py:85`), so the frozen code computes the
per-variable static standardisation `static_stats["m_<v>"]`, `["logs_<v>"]` (`sonde/lstm.py:155-166`) over every fit
site-variable that has a climatology - including site-variables whose reference window ends inside the val block.
The reviewer demonstrated it: adding +3.0 to ONLY the val-block observations inside such a window moved site 4's
standardised static inputs on train-block fit rows from -0.4206 to -1.0100 and from -0.1198 to -0.5227.

Why the lead is ordering the fix rather than a disclosure: it is the same bright line as F-03 - no statistic
computed over data after the issue day may enter a fit input - and a bright line that bends for a small magnitude
is not a bright line. It leaks the val block into fit inputs, and the val block is what performs model selection,
so the contamination runs straight into the selection this project exists to protect. Decisively: nothing has been
fitted yet, so this is a pre-fit fix and not a retraction of any result.

Conditions, all of them:
(a) The fix goes in `data_v2.py`. `sonde/lstm.py` is code-pinned and is NOT to be edited. The intended mechanism is
the one already used for `floor`: `data_v2.py` computes the statistics itself and passes them through the `frozen`
dict, which the frozen code consumes (`lstm.py:97-98` for `floor`). **If `lstm.py` does not already honour a
`frozen["static_stats"]` (or equivalent) extension point, STOP and report to the lead before editing anything.** The
lead previously ordered a change that would have rewritten a code-pinned file and had to correct the ruling; that
will not be repeated. Tell the lead what the real options are and wait.
(b) Restrict the statistics to fit site-variables whose reference window ends in the train block. Reuse the existing
predicate `window_ends_in_train_block` (`prep.py:274-283`) - do not write a second predicate with the same meaning.
(c) Be explicit in the code and in your report about the distinction between excluding a site-variable from the
POOLED standardisation and blanking that site-variable's own inputs. A site whose own window ends in the val block
already has its own statics blanked on train-block rows (`usable` False), so it must not define the scale either;
but excluding it from the pooled statistics must not change the blanking behaviour of any other site.
(d) The comment at `data_v2.py:83-84` currently asserts "no val-block observation enters a cross-site constant".
The reviewer established that this is false. Correct it, and make the corrected comment state what is actually
guaranteed and by which predicate. A false comment in the code is a defect in its own right.
(e) Regression test, built from the reviewer's own probe (they used `tests/test_sonde_v2.py::_synth_data`, 10 sites,
FIT = sites 0-5, site 0's DO first finite value moved to `te - 400` so its window ends 330 days into the val
block): perturb ONLY val-block observations inside that window and assert that `static_stats` AND every
standardised static input on train-block fit rows are unchanged. The test must fail against the current code and
pass after your fix - demonstrate both and quote the output.
(f) The package gets a dated follow-up entry recording that the F-03 fix closed four paths and left one; that the
residual was found by independent review; that it was fixed before any fit; and the rule that no write-up may state
"the leakage path is closed" without naming F03-1 and its fix. Do not edit the existing 0444 package file - add a
new dated file and tell the lead its sha256 so the lead can pin it.

LEAD RULING F-2 (on finding F03-2): the three unprotected behaviours get tests BEFORE the first fit, not in a later
deviation.

5 of 18 mutations survive the suite: test 431 does not protect the in-path blanking of the GBM fit, ES or forecast
table (blanking a copy passes it); the hourly-channel blanking is untested because `hourly=False` everywhere; and
the Chronos reassembly order within a group is untested. The code is correct by reading and by probe - this is about
the guards, not the behaviour. The lead has just ruled project-wide that a guard which passes its own mutant is not
a guard, so these cannot wait. For each of the three: write a test, show the mutant that the current suite misses,
and show that mutant failing your new test. At least one test path must run with `hourly=True`.

LEAD RULING F-3 (on finding F03-3): the package's SS8 overstates and the correction is recorded rather than blessed.

SS8 claims V12b carries the F-06 and F-09 corrections. The reviewer found V12b lines 455 ("the same check runs
before every further booster") and 457 ("from the lock to the end of the process") unchanged, so that claim is not
true of the V12b text. F-07 and the five untested GPU behaviours ARE corrected. Your follow-up entry records the
correct readings: V12b corrects F-07 and the five GPU behaviours; it does NOT correct F-06 or F-09. Do not edit the
0444 package. If F-06 and F-09 still need correcting in substance, say so plainly and propose how, but change
nothing about them without a further ruling.
```
