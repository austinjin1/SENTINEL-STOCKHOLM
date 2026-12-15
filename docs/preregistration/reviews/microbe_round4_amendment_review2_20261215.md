# Independent review 2 — M3 SENTINEL-Microbe round-4 amendment, revision 2

**Reviewer:** independent reviewer, no workstream. Reports to the project lead.
**Date:** 2026-12-15
**Artefact reviewed:** `docs/preregistration/microbe_round4_amendment.md` (rev 2)
**Supersedes review 1:** `docs/preregistration/reviews/microbe_round4_amendment_review_20261215.md`,
sha256 `09cf0f420602d1aaa426353ec229fe4d3468cf73609d87ae7c986137aa25cd18`, verdict FAIL.

| | |
|---|---|
| sha256 **before** this review | `ab2fcddc40ea5306d47eb84ba0bea01ee7b25d6dd4f1c74b7ebfca46a0703aee` |
| verified at | 2026-12-15T17:52:20-05:00 (22:52:20Z) |
| sha256 **after**, immediately before this verdict was written | `ab2fcddc40ea5306d47eb84ba0bea01ee7b25d6dd4f1c74b7ebfca46a0703aee` |
| verified at | 2026-12-15T18:01:32-05:00 (23:01:32Z) |
| mode / stamp state | `0664`, 37,339 bytes, mtime 2026-12-15 17:50:13 -0500, **unchanged across the review**; NOT stamped |
| superseded rev 1 | `c99a481a08540a039f0148db199884783fec2cf5ae139787008595e3dde5e39a` |

The artefact was not modified by this review. No workstream file was edited. No `.npz`, registry row,
`scores.json` or look-state file was created or changed. This review is staged `0664` and is not stamped.

---

## VERDICT: **PASS WITH CONCERNS**

**Recommendation: stamp rev 2 as a bounded measurement programme with no claim available, after the four
corrections in "Required before stamping" are made.** That is the honest shape of this artefact. It
pre-registers a programme that has already failed its own gate on three of four conditions, asks for no
claim, and closes the England look with no conditional. Pre-registering a measurement whose expected
answer is "no" is a legitimate and valuable thing to do.

**Both rev-1 blocking findings are closed and I verified the closure independently**, not from the report:

- **B1 restored.** `testlook.frozen_files()` returns **68** files with **0** round-4 paths;
  `testlook.scoring_code_sha256()` is `20343b04c74f4d5505e43f753cdba3a73f499aa9cbe3825393de6e11d0e7b7f0`,
  equal to the stamped value in both `FREEZE_microbe.json` and `M3_test/TEST_LOOK.json`, and **not** the
  breach value. The live set equals the stamped 68-file manifest **as a set** — symmetric difference empty
  in both directions, 68 distinct entries each side.
- **B2 closed.** The r = 0.8 → r = 0.5 substitution is now declared as **D4-1** with its effect, its
  direction and §6's withdrawal of rev 1's denial. Assessed against the lead's ruling — *declared and
  bounded, not quietly conformant* — **§0.4 meets that standard**: it states the stamped value, the new
  value, the reason, the determinand-level effect (the trigger fires at ICC 0.10 as well as 0.20), the
  direction (strictly more conservative, can never manufacture a label), and that round 3's own evaluations
  are untouched. It does not claim compliance with item 5's "as stamped" clause; it asks for a ruling.

The concerns are of two kinds: **one latent leak path that reaches further than reported** (C1, new), and
**three stated figures that do not reproduce** (C3–C5, new). None of them overstates a result, opens an
England path, or weakens a gate. Every correction runs against VIA-E or is neutral.

---

## Scope and method

Denominators are stated throughout. Claims are reported as what a call **does**.

- Registry `results/registry.jsonl`; round-4 rows isolated on `experiment.startswith("microbe_round4")`.
- Round-4 code: 4 files (`sentinel/models/microbe_r4/{__init__,viae}.py`,
  `scripts/train/round4/r4a_{dev,prep}.py`) plus the new test — 5 files, matching `ROUND4_FILES`.
- Prediction corpus `/shared/data03/bcheng/microbe_r4/dev` (274 `.npz`), prep dir, and `prep/meta.json`.
- All work in `python3 -B -I` **from files on disk** — no `python -c`, no stdin heredoc — 4 threads,
  `nice 10`. `pytest` run with `python3 -B -m pytest`. No GPU acquired; `CUDA_VISIBLE_DEVICES=""` set for
  the two scripts that import torch. Nothing written to `/` (83 GB free, unchanged).
- **England:** not read, not touched, not computed against. No `M3E/` or `ea_england` path, split,
  experiment, partition or label was opened. Two calls touch England-side *code*:
  `testlook_ea.FROZEN_GLOBS` (a tuple of 8 strings) and `testlook_ea.scoring_code_sha256()` (a hash of
  repository source files). Both are pure source reads with no look state, no label and no data; the
  second is the assertion in the suite's own test 13, which the lead's hold determination already
  verified at `6f2c66da…`. **I did not plant any file inside the repository** (see C-probe below): doing
  so would have recreated the incident on a spent, unrepeatable look.

---

## Part 1 — The restoration and the manifest arithmetic

### 1a. The hash is restored (verified, not read)

| check | result |
|---|---|
| `frozen_files()` size | **68** |
| round-4 paths inside it | **0** (`microbe_r4`, `/round4/`, `r4a_` all absent) |
| `scoring_code_sha256()` | `20343b04c74f4d5505e43f753cdba3a73f499aa9cbe3825393de6e11d0e7b7f0` |
| == `FREEZE_microbe.json.scoring_code_sha256` | **True** |
| == `M3_test/TEST_LOOK.json.scoring_code_sha256` | **True** |
| == breach `68bea25f…` | **False** |
| `set(frozen_files()) == set(FREEZE.scoring_code_files)` | **True**; `extra = []`, `missing = []` |
| `scripts/train/microbe_*.py` matches | 16 files, **0** of them round-4 |

### 1b. The 68 / 43 / 25 decomposition is correct, and the trap is real

| population | size |
|---|---|
| glob-matched files (7 NEON globs expanded) | **43** |
| `import_closure()` | **43** |
| intersection | **18** |
| union = the stamped manifest | **68** |
| closure files matching no glob | **25** |
| glob files not in the closure | **25** |

`globs == import_closure()` is **False** despite both being 43 — exactly the coincidence the amendment
warns about at line 304. 43 + 43 − 18 = 68. The amendment's decomposition ("the 7 globs (43 files) plus 25
import-closure files") is correct, and its note to the next measurer is the right note.

For the record, so the three circulating numbers are retired: **68** is the stamped manifest and the only
figure that means "the frozen set"; my rev-1 **70** was `frozen_files()` on the contaminated tree
(68 + 2); the **45** was the glob subset on the contaminated tree (43 + 2). Three populations, one name.

### 1c. Assessment of the chemtox coupling (your question 8) — **not tolerable as-is; needs its own entry, on the chemtox side**

I traced the edge rather than inferring it. The chain, in full:

```
scripts/eval/events_microbe.py            (a testlook ENTRY_POINT)
  -> sentinel/models/microbe/baselines.py:291
       elif name == "tabpfn_clr":
           from sentinel.models.chemtox.tabpfn_model import load_tabpfn
  -> sentinel/models/chemtox/tabpfn_model.py
  -> sentinel/models/chemtox/__init__.py
  -> sentinel/models/chemtox/{evaluate,features}.py
```

A second identical edge exists at `sentinel/models/microbe/v4mr.py:385`.

**What this means.** **4 of the 68** files whose bytes determine the spent NEON look's scoring hash —
5.9 % — belong to another workstream. Any edit chemtox makes to those four files moves
`testlook.scoring_code_sha256()` and breaks re-verification of a spent, unrepeatable look. Chemtox has no
way to know this.

**The sharpest part.** The import sits inside an `elif name == "tabpfn_clr":` branch, i.e. it is **function-local
and unreachable for microbe**: `LEAD_RULING_NO_TABPFN_20261208_rev1` removed TabPFN from every microbe
role, and `FREEZE_microbe.json` carries no TabPFN entry in any role (0 of 8, §4 below). `_imports()` uses
`ast.walk`, which captures imports at any nesting depth, so the hash is coupled through a branch microbe
can no longer take. **The coupling is pure hash surface with no runtime dependency.**

**My view on the remedy.** Do **not** edit `sentinel/models/microbe/baselines.py` or `v4mr.py` to remove
the dead import: those files are inside `sentinel/models/microbe/*.py` and editing them would itself move
the hash — the same mistake in the opposite direction. The right remedy is a **monitoring entry, not a
code change**:

1. Record in the freeze's own documentation (or an incident-adjacent note) that four named chemtox files
   are load-bearing for the NEON scoring hash, with this trace.
2. Give chemtox the warning: a note in `sentinel/models/chemtox/__init__.py`'s docstring, or an entry in
   whatever change-control chemtox follows, saying these files are pinned by another workstream's spent look.
3. The detection already exists and is adequate: `test_spent_neon_look_scoring_hash_is_still_the_stamped_value`
   fails on a chemtox edit exactly as it would on a microbe edit. What is missing is only that the test
   must be in a path chemtox's own checks run, not only M3's.

Verified by reading, so the entry is accurate: the four files are
`sentinel/models/chemtox/{__init__,evaluate,features,tabpfn_model}.py`.

---

## Part 2 — The new test (your item 1): **13 of 13 pass, and it survived every attempt to defeat it**

`pytest tests/test_microbe_r4_frozen_globs.py` → **13 passed in 1.36 s**. The 13 decompose as 8 named
tests plus one 5-way parametrisation over `ROUND4_FILES`, which is where the claimed count comes from.

I then attacked it. **Nothing was planted inside the repository** — all filesystem plants went to a
throw-away tree under the scratchpad, mirroring the suite's own `tmp_path` control, and were removed.

**Probe A — does the glob-size pin actually fire?** (your specific ask) **Yes.**

| list passed to the pin's assertions | result |
|---|---|
| the real lists (7, 8) | PASS |
| NEON + one appended glob (8, 8) | **FAIL — pin fires** |
| England + one appended glob (7, 9) | **FAIL — pin fires** |

Adding a glob to either set makes the suite fail rather than silently widening the hazard, which is what
the pin is for.

**Probe B — `fnmatch` (the string test) vs `root.glob` (what the guard really does).** The string test
uses `fnmatch`, whose `*` crosses `/`; the guard uses `pathlib.glob`, whose `*` does not. I checked six
cases against an authoritative temp-tree `root.glob` expansion:

| path | glob | fnmatch | real `root.glob` |
|---|---|---|---|
| `scripts/train/microbe_r4_dev.py` | `scripts/train/microbe_*.py` | True | True |
| `scripts/train/round4/r4a_dev.py` | `scripts/train/microbe_*.py` | False | False |
| `scripts/train/microbe_x/deep/y.py` | `scripts/train/microbe_*.py` | True | **False** |
| `configs/microbe/sub/r4a.yaml` | `configs/microbe/*.yaml` | True | **False** |
| `sentinel/models/microbe/r4a.py` | `sentinel/models/microbe/*.py` | True | True |
| `sentinel/models/microbe_r4/viae.py` | `sentinel/models/microbe/*.py` | False | False |

`fnmatch` is **never laxer** than the guard, so the string test **cannot produce a false negative**; where
the two differ it is stricter. Combined with test 10, which exercises the real `root.glob` path on a
planted tree, both semantics are covered. This is well designed and I could not break it.

**Probe C — plant each hazard class and run the guard's own expansion.** 9 planted paths, temp tree:

| planted path | caught by NEON globs | caught by England globs |
|---|---|---|
| `scripts/train/microbe_r4_dev.py` (the incident path) | **CAUGHT** | — |
| `scripts/train/microbe_anything.py` | **CAUGHT** | — |
| `sentinel/models/microbe/r4a.py` | **CAUGHT** | **CAUGHT** |
| `configs/microbe/r4a.yaml` | **CAUGHT** | **CAUGHT** |
| `configs/events/microbe.yaml` | **CAUGHT** | — |
| `scripts/data/microbe_ea_partition.py` | — | **CAUGHT** |
| `scripts/train/round4/r4a_dev.py` | — | — |
| `sentinel/models/microbe_r4/viae.py` | — | — |
| `tests/test_microbe_r4_frozen_globs.py` | — | — |

5 of 9 caught by NEON, 3 of 9 by England, and the three round-4 paths caught by neither — which is the
intended outcome, confirmed at the filesystem level and not from prose.

**Probe D — a round-4 file the hand-written `ROUND4_FILES` omits.** `ROUND4_FILES` is maintained by hand;
test 2 guards against *stale* entries but nothing guards against a *missing* one. Test 8's filter keys on
the substrings `microbe_r4`, `/round4/`, `r4a_`, so a hypothetical `scripts/train/microbe_setnet.py` would
slip past it. **But tests 11 and 12 are unconditional**: any file entering a frozen set moves the hash and
breaks set-equality with the 68-file manifest, so it fails regardless of its name. The coverage is layered
correctly; the substring filter is a convenience, the hash is the guarantee.

**Probe E — one honest qualification.** `BREACH_NEON_SCORING_SHA256` is **documentation, not detection**.
I simulated a re-breach by re-adding the two scripts at their old paths and got
`1adae1b38c532994c2f94300c80c65147fd545e1539143ca5c02d15708045233`, **not** `68bea25f…`, because the two
files' bytes changed when they moved (`r4a_dev.py` 15,337 → 17,983 bytes; `r4a_prep.py` 7,360 → 7,405). So
the `!= BREACH` assertion can never fail for any realistic regression; the protection is entirely the
`== STAMPED` assertion, which is unconditional and sufficient. §2.3's description ("asserts … that the
NEON hash equals the stamped value and is not the breach value") is literally true and the second clause
is inert. Worth one sentence in the test docstring so nobody later relies on it. **Severity: minor.**

---

## Part 3 — CONCERNS

### C1 (the main concern, NEW and larger than reported). The unvalidated-arm defect is not confined to the oracle: registering the 224 rows has already made "best registered comparator" self-referential.

**First, both of M3's self-reported facts reproduce by execution, independently.**

**(i) There is no oracle code.** `scripts/train/round4/` and `sentinel/models/microbe_r4/` contain **4
files in total**, none matching `oracle` (case-insensitive). No oracle directory exists under
`/shared/data03/bcheng/microbe_r4/` — the only entries are `dev` and `prep`. Confirmed. (Oracle/headroom
instruments do exist in other workstreams — `scripts/eval/hydromet_r5/headroom.py` among 16 files
repo-wide — so there is prior art for the eventual guard to be reviewed against.)

**(ii) `score()` accepts an arm in neither `ARMS` nor `ARMS_DESCRIPTIVE`.** Reproduced, not read. I copied
the 19 real fold files of `release_001_to_002 / viae_vdoff / seed0` into a throw-away tree, renamed the arm
token to `ORACLE_label_leaking`, redirected the module's `OUT` to that tree, and ran `score()` with
`log_registry=False`:

```
arms the scorer accepted : ['ORACLE_label_leaking']
UNKNOWN arm was scored   : True
rows it would emit       : 16
every row marked complete: True   (complete=True is the ONLY gate on registration)
folds recorded per row   : [19]
split it would use       : neod_dev/release_001_to_002_cv
=> with --log-registry these 16 rows WOULD be written as
   experiment 'microbe_round4/r4a_dev', model='ORACLE_label_leaking', metric='r2'
```

**Denominator note:** I get **16 of 16** targets where M3 reported 12. Both are real — the count is
however many of the cell's 16 targets clear `np.isfinite(r2)` and `n >= 10`, so it depends which cell is
copied. The defect is identical; only the row count varies.

**Precision on which axis is unguarded.** Of the four tokens `score()` splits out of the filename:

| token | validated? | what happens to a forged value |
|---|---|---|
| `scheme` | **yes, incidentally** — `n_folds.get(scheme)` is `None` for anything outside `SCHEMES`, so `complete` is False and the cell is not registered | blocked |
| `seed` | **yes, incidentally** — `int(seed.replace("seed",""))` raises `ValueError` | blocked |
| `fold` | unused after the split | harmless |
| **`arm`** | **no** — used directly as `model=arm`; `COUNTED_ARMS` only sets the `counted_arm` boolean | **registered, with `counted_arm: False`** |

So `arm` is the single unguarded axis, and `counted_arm: False` records the problem without preventing it.

**Now the part that goes beyond the oracle, and is live today.** I traced how far an unvalidated arm name
can travel.

**It does *not* reach `pass_refs` or `strongest_simple_baseline`.** `registry_table()` in
`scripts/eval/microbe_freeze_candidate_v2.py` — the function behind both the candidate selection and
`microbe_ssb_no_tabpfn.py` — stops it twice over:

1. It requires `config["model"]`. `score()` writes `config["arm"]`. All **224 of 224** round-4 rows carry
   `arm` and **no** `model` key, so every one is dropped: `registry_table()` has 90 entries and **0** are
   round-4 or forged names.
2. Candidate pools are then intersected with the 23-name `PARITY` allow-list, which contains **0**
   round-4 arm names.

Barrier 2 is a declared allow-list and is sound. **Barrier 1 is a field-name mismatch, not a decision** —
it holds only as long as nobody renames `config["arm"]` to `config["model"]`, which is the kind of tidying
a future revision does without thinking. It should be made explicit.

**It *does* reach the comparator query that §3.2 and §7 actually use — and already has.** The query shape
"the best registered non-TabPFN comparator per target on that split" filters on workstream, `metric ==
"r2"`, target presence and `"TabPFN" not in model`. **It applies no model and no experiment allow-list.**
Run today on `neon_dev/release_001_to_002_cv`, it sweeps two experiments — `microbe_phase1_cv` (64 rows)
and `microbe_round4/r4a_dev` (64 rows) — and returns a **VIA-E arm as the "best comparator" on 9 of the 16
determinands**:

| determinand | "best comparator" it returns | value |
|---|---|---|
| log_ca, log_cl, log_dic, log_nh4, log_so4, log_uv254 | **`viae_seqoff`** | 0.207, 0.056, 0.403, −0.876, 0.124, −0.013 |
| do_sat, log_tp | **`viae_single`** | −0.081, −0.247 |
| ph | **`viae_vdoff`** | 0.380 |
| do, log_chla, log_doc, log_no3, log_sc, log_tn, log_turb | genuine comparators | — |

Three consequences, all in the artefact:

- **It is self-comparison.** On six determinands the "comparator" is `viae_seqoff` — the arm §2.2 has just
  demoted to descriptive and declared "**not usable for attribution**". An arm cannot be excluded from
  attribution in §2.2 and be the yardstick in §3.2.
- **One printed figure already moves.** §3.2 prints `log_tp` **+0.002**. Under the unfiltered query the
  best entry is now `viae_single` at −0.2469, giving **−0.004** — a sign flip on the one target where
  VIA-E was not behind. Under §3.1's named 9-model set it is +0.002 against `Ridge[genus-CLR]`. The figure
  is right under one reading and wrong under the other, and the file does not say which.
- **§7's reproduction bullet is now ambiguous.** "§0.1's gate figures reproduce from the 224 rows" is true;
  "behind on 7 of the 8 targets that have a comparator" depends on an unstated filter.

**So the five-part fix you approved is necessary for the ordinary arms too, not only for the oracle.** The
round-4 arms are already inside the comparator-query namespace: same workstream, same `metric`, same
`neon_dev/*_cv` splits. Directory separation and a distinct experiment would not have helped here, because
these rows are legitimately in `dev/` and legitimately in `r4a_dev`. What is needed in addition is that
**every comparator query names its experiment allow-list**, and that `config` carries a field marking a row
as candidate-side rather than comparator-side. I would add that as a sixth part.

**Severity: a required correction to the artefact (the three statements above), and a precondition on the
code (already ruled).** It is latent for the oracle — I confirm M3's inventory exactly: **274 of 274**
files in `dev/` carry a known arm (`viae` 103, `viae_seqoff` 57, `viae_single` 57, `viae_vdoff` 57), **0**
unknown, all filenames split into 4 `__` parts, no oracle files, nothing running — but it is **live, today,
for the self-comparison case**.

### C2. §3.3 as a specification (your item 3): a good instrument, **not yet specific enough for a guard reviewer to judge compliance**

Assessed against your standard, not against the missing code.

**Is it an upper bound on the right quantity? Not as stated — two gaps.**

1. **Model-class gap.** §3.3 says the oracle "bounds what **any** vocabulary-invariant model could achieve
   on this shift". An oracle fitted over *the comparator family* bounds **that family's** label-supervised
   ceiling. It is not an information-theoretic bound and does not constrain a model of a different class:
   a set encoder could in principle exceed a label-supervised genus-table ridge. The word "any" is doing
   work the construction does not support, and nothing explains why a genus-table oracle bounds a
   *vocabulary-invariant* model specifically.
2. **Quantity gap.** The gate quantity is a **margin** (`viae` − comparator ≥ 0.20); the oracle yields an
   **absolute** out-of-fold R². §3.3's first bullet — "if the oracle bound on a determinand is itself below
   the bar, no architecture can clear it" — compares an absolute ceiling against a margin threshold, which
   does not follow. The valid inference is `margin ≤ oracle − best_comparator`, which is a usable bound,
   but it is not the one written.

**Can it leak into a confirmatory path?** Not through §3.3's own text, which says development rows only and
never a claim. But **C1 is exactly that leak path**, and it sits in `score()`, not in the oracle — your
reading is right, and it reaches further than the oracle (C1).

**Is "descriptive by construction" enforced in code?** **No. There is no code.** §3.3 says "label-using and
therefore **descriptive by construction**"; *by construction* names a property of an artefact that does not
exist. Under your ruling that is a specification gap, not an amendment defect — but then the specification
must be reviewable, and it is not. **A guard reviewer could not today tell whether a submitted oracle
complies**, because §3.3 does not fix:

1. **Which models** constitute "the comparator family" for the oracle — by name, as §3.1 now does for (a).
2. **What "with labels from the target release" does operationally.** "Fit … with labels from the target
   release … on the same folds, and report its out-of-fold R²" is ambiguous between (i) refitting on
   target-release rows *within the training fold* and scoring out-of-fold, and (ii) fitting on the scored
   rows themselves. (ii) is an in-sample ceiling, not an out-of-fold quantity, and the two differ by a lot.
   A guard cannot be reviewed against an ambiguity.
3. **The quantity bounded, as a formula** — absolute ceiling or margin ceiling (see gap 2 above).
4. **The namespace**: experiment name, split name, output directory, and the mandatory label-leaking flag
   on every row.
5. **How "never a claim" is enforced**: exclusion from every comparator pool by name *and* directory,
   `score()` refusal of unknown arms, and the positive control.

Items 4 and 5 are the five-part fix you approved — they belong **in §3.3's specification**, not only in the
implementation plan, precisely so the guard can be reviewed against them. **Recommendation: §3.3 may be
stamped as a specification once items 1–3 are written in and the "any model" / "below the bar" claims are
corrected; items 4–5 should be named in §3.3 as the guard's required properties.**

### C3 (NEW). `phi_mode` and `extra_params` are recorded in **0 of 274** folds on disk.

§2.2 states "Each fold records `phi_mode` and `extra_params`", and §0.2 states "Trainable parameters
added: **0** (recorded per fold as `extra_params`, measured 0)".

I read the `info` blob of all **274 of 274** `.npz` files. The `phi_mode` key is absent in **274 of 274**;
`extra_params` is absent in **274 of 274**. The registry rows do not carry them either: the `config` of all
**224 of 224** rows has keys `arm, counted_arm, folds, folds_expected, kcap, mass_retained, scheme, seed`
and neither field.

The code at `scripts/train/round4/r4a_dev.py:233` does write both — but every fold on disk was fitted by
the pre-move script, so the fields will appear only on folds fitted from now on. The statement is a
forward-looking property written in the present tense about an existing corpus. §2.1's `mass_retained`
claim, by contrast, **is** true of all 274 files.

**This matters because it is the evidence §0.2 cites for the M4 fix.** I verified `extra_params = 0` a
different and stronger way (C-verified below), so the conclusion holds — but the file's stated evidence
does not exist yet. **Required:** say "records from this revision onward", or re-score so the fields exist.

### C4 (NEW). `128,724 × 64 = 8,238,336`, not `8,239,936`. The figure is wrong by 1,600 and appears twice.

§0.2 line 48 prints "`128,724 × 64 = 8,239,936`" and §2.2 line 270 prints "Adds 8,239,936 free
parameters". The product is **8,238,336**, which I confirmed by direct measurement of the embedding
tensor: `emb.weight.numel() == 8,238,336`. The code comments say "8.24M" and are fine. My rev-1 review
wrote "≈8.24 million" and so did not pin it — this one is mine to have missed first time.

### C5 (NEW). §3.1's "named by model" comparator set does not match what is on disk: **7 of 9** exist, and §3.2 uses a 10th that is not named.

§3.1 fixes rev 1's M3 by naming nine comparator models. On **both** cross-release directions, 8 comparator
models are registered (8 models × 8 primary targets = 64 rows each). Against §3.1's list:

- **present, 7 of 9:** `GlobalMean`, `RF[genus-CLR]`, `Ridge[DOY+location]`, `Ridge[genus-CLR]`,
  `V4-Ridge[harmonised-ESV-CLR]`, `V4-XGB[harmonised-ESV-CLR]`, `XGB[genus-CLR]`.
- **named but absent on both directions, 2 of 9:** `Ens[Ridge[genus-CLR]+XGB[genus-CLR]]`,
  `WA-PLS[V4 units, sqrt]`.
- **present but not named, 1:** `RF[DOY+location]`.

That last one is load-bearing: §3.2's printed `do −0.350` is measured against `RF[DOY+location]` (0.197),
which §3.1's set excludes. Under §3.1's own set the `do` margin is **−0.314** against `Ridge[DOY+location]`
(0.162). The direction is *against* VIA-E — §3.2 overstates its own miss — but §3.1 and §3.2 are measuring
against different sets while reading as though they were the same, which is the defect rev 1's M3 was
about. The "behind on 7 of 8 / 8 of 8" headlines are unaffected: both hold under either set.

### C6 (minor). The breach-value sentinel is inert.

See Probe E. One sentence in the test docstring.

### C7 (minor). `frozen_random_phi` is drawn once per **seed**, not per fold.

§0.2 says "drawn once per fold" and the docstring says "held constant for the whole fold".
`frozen_random_phi(phi_real, seed)` seeds `default_rng(990_000 + seed)` from the seed alone, so the table
is **identical across all 19 folds of a seed** and differs between seeds (verified: identical on repeat
call, different for seed 0 vs 1). This is *better* than per-fold variation — it holds the control fixed
within a seed — but the wording should match.

### C8 (minor). The moment match is marginal-only.

`frozen_random_phi` matches per-dimension mean and sd (verified: max |Δmean| 5.3e-5, max |Δsd| 4.0e-5 over
64 of 64 dimensions, i.e. within ~0.3 % of each dimension's sd). It draws Gaussians, so higher moments and
the shape of each PCA component's distribution are not matched. That is a second-order concern, not a
capacity confound, and does not affect the M4 conclusion — but if `viae` beats `viae_randphi` it is worth
saying in the write-up that scale and capacity were matched while distributional shape was not.

---

## Part 4 — Items verified clean

### Item 4 — the M4 replacement arm: **verified by measurement, and it inherits neither defect**

I counted trainable parameters directly rather than trusting the `extra_params` field (which, per C3, is
not written to any existing fold anyway):

| arm | `phi` mode | net params | **optimiser params** | random table `requires_grad` |
|---|---|---|---|---|
| `viae` | real | 92,817 | **92,817** | — |
| **`viae_randphi`** | random | 92,817 | **92,817** | **False** (and not an `nn.Parameter`) |
| `viae_vdoff` | real | 92,817 | 92,817 | — |
| `viae_single` | real | 92,817 | 92,817 | — |
| `viae_seqoff` *(descriptive)* | learned | 92,817 | **8,331,153** | — |

- **Equal capacity is structural, not recorded.** `viae_randphi` and `viae` hand the optimiser **exactly
  the same 92,817 parameters**. The random table is a plain tensor from `torch.from_numpy`, never wrapped
  in `nn.Parameter`, never appended to `params`, and `n_extra` is hard-wired to `0 if emb is None`. There
  is no path by which it could be trained.
- **`viae_seqoff`'s confound is confirmed at 8,331,153 − 92,817 = 8,238,336** extra parameters, and it is
  now in `ARMS_DESCRIPTIVE`, `counted_arm: False` on all 48 of its registry rows, and excluded from
  attribution. (Subject to C1: it is nonetheless being returned as a "comparator" by the §3.2 query.)
- **It does not inherit the zero-contribution defect, and the premise does not arise.** `pack()` is now
  `phi_t = emb(gi_t) if emb is not None else phi[gi_t]` — `real` and `random` take the *same* indexing
  path, so the pooling arithmetic is bit-identical. Every window, seen or unseen, carries a vector from
  the same distribution, so no window contributes an inert constant, `wsum` is not polluted, and the set of
  contributing windows is identical to `viae`'s. The only thing destroyed is the window→vector
  association. **This is the right control.**
- `--arm` is constrained to `sorted(ALL_ARMS)` = 5 names, so no sixth arm can be run.
- `viae_randphi` has **0** fitted folds, as §3.2 states, so **DG-R4(b) is genuinely open** and the file
  does not claim otherwise.

### Item 2 — the §0.1 gate table: **all 14 registered cells reproduce exactly**

Recomputed from the 224 rows, mean pooled R² over the 16 determinands:

| scheme | arm | seed 0 / 1 / 2 | amendment |
|---|---|---|---|
| `lodo` | viae | **+0.0900 / +0.1392 / +0.0927** | +0.0900 / +0.1392 / +0.0927 ✔ |
| `lodo` | viae_single / vdoff / seqoff | +0.1139 / +0.0826 / +0.0989 | identical ✔ |
| `release_001_to_002` | viae | **−0.1378** | −0.1378 ✔ |
| `release_001_to_002` | single / vdoff / seqoff | −0.1164 / −0.1134 / −0.0816 | identical ✔ |
| `release_002_to_001` | viae | **−0.0754** | −0.0754 ✔ |
| `release_002_to_001` | single / vdoff / seqoff | −0.0901 / −0.1232 / −0.3004 | identical ✔ |

Condition by condition:

- **(c)** `viae` 0.0900 / 0.1392 / 0.0927 against 0.3472 (`V4-MR-XGB[V4-3000 + genus + family + order]`;
  27 of 43 non-TabPFN `lodo_cv` models carry all 16, top six 0.3295–0.3472) → gaps **−0.257 / −0.208 /
  −0.254** against a 0.02 tolerance. **Failed by 10–13×**, in every seed, robust to which comparator is
  called best. ✔
- **(a)** behind on **7 of 8** (001→002, −0.135 to −0.547) and **8 of 8** (002→001, −0.023 to −0.319),
  under both the unfiltered pool and §3.1's named set (modulo C5). **Not evaluable on 8 of 16**: GEO
  determinands have **0 of 8** non-round-4 comparators on either direction. ✔
- **(d)** `viae` seed 0 R² > 0 on **3 of 16** (001→002) and **5 of 16** (002→001). ✔
- **(b)** open; the control has no folds. ✔

**Is the file honestly framed as a measurement programme throughout? Yes — I looked for surviving claim
language and found none.** §0.1's heading says it outright; §3.1 keeps the gate "unchanged as a decision
rule, because weakening a gate after seeing it fail is the one move this round must not make"; §3.1 commits
to ending as a measurement; §6 contains no claim authorisation; "P(England label | this file) = 0, with no
conditional anywhere" at line 36–37, and §3.4 closes with "**This file authorises none of them.**" I found
no "state of the art", "first in class", "beats", "outperforms" or "demonstrates" anywhere. The one
residual tension is C1's self-comparison, which is a measurement defect, not claim language.

### Item 5 — the 224 rows and the `--score` refusal: **verified, denominators right**

- **224 rows**, experiment `microbe_round4/r4a_dev` (224 of 224), workstream `M3-microbe` (224 of 224),
  metric `r2` (224 of 224), **all** splits beginning `neon_dev/` (96 `lodo_cv`, 64 each direction), **all**
  from `scripts/train/round4/r4a_dev.py`, **0** superseded, written 22:45:23Z–22:45:37Z.
- **14 registered (scheme, arm, seed) cells × 16 targets = 224.** Exact.
- `folds == folds_expected == 19` on **224 of 224**; **0** rows where they differ.
- `counted_arm` is `True` for the 11 counted cells and **`False` for all 3 `viae_seqoff` cells** (48 rows).
- **The refusal fires.** Code path verified and the outcome confirmed on disk:
  `release_002_to_001 / viae / seed1` is at **8 of 19** folds and has **0** registry rows; `viae` has 80
  rows = 5 complete cells × 16, not 6. The incomplete cell is printed as `INCOMPLETE` and written to
  `scores.json` only.
- Caveat already covered: the completeness check is also what incidentally blocks a forged *scheme*, but
  it does nothing about a forged *arm* (C1).

### Item 6 — the re-measured budget: **reproduces to the digit**

From `info.fit_s` over **274 of 274** units:

| | amendment | measured |
|---|---|---|
| min / median / mean / max | 3.4 / 29.4 / 38.1 / 171.8 s | **3.4 / 29.4 / 38.1 / 171.8 s** ✔ |
| consumed | 2.90 GPU-h | **2.90 GPU-h** ✔ |
| 684 units at the mean | 7.24 GPU-h | **7.24** ✔ |
| 684 units at the median | 5.58 GPU-h | **5.58** ✔ |
| declared total | ≤ 10.0 GPU-h | consistent: 7.24 + 1.81 + 1.0 = 10.05 ≈ 10.0 |

The line items are internally consistent and the 7.24 figure is the one rev 1 denied. CPU is now one
number (≤ 20 h in both the budget and the kill rule). **Disk measured:** prep 63.6 MB (61 MiB), dev
4.15 MB over 274 files → 10.4 MB at 684 → **≈ 0.074 GB**, matching "≈ 0.1 GB"; `dev_smoke` is gone, as
§3.2 states — only `dev` and `prep` remain. **"At least 65 GB of free disk on `/`"** is now stated
correctly (83 GB free, 98 % used).

### Item 7 — the corrected counts: **all seven reproduce**

| correction | amendment | verified |
|---|---|---|
| fusion margins, 8 of 8 | −0.0058 to +0.3891, one p_site < 0.05 (`log_doc` 0.006) | **exact**; rev 1's "+0.016 to +0.085" was indeed the middle 6 of 8 |
| tier-0 | "not significantly beaten"; `do` −0.091 (p 0.552); `p_site ≤ 0.03` on 3 of 8; margin in [+0.12,+0.81] on 7 of 8 | **exact** |
| §1.4 like-for-like, same 2 arms both sides | 1.665 / 0.601 / 0.586 / 0.509 / 0.355 / **0.322** / 0.297 / 0.191 | **all 8 exact**, including the `log_tn` correction 0.372 → 0.322 |
| head-room | 0.19 to 1.67 | **0.191 to 1.665** ✔ |
| SE pool | 30 of 32, the two excluded being `log_doc` vs `rf_clr_tuned` and `log_dic` vs `genus` at p_site = 0.000 | **exact** |
| disk | ≈ 0.1 GB, not 1.2 GB | **exact** |
| 65 GB | free **disk** on `/`, not RAM | **corrected** |
| GEO load | refuses unless exactly 16 targets load | code confirmed; 16 targets load in practice (the fallback branch is not reachable silently) |

§0.3's MDE table, §1.1–§1.4's registry figures and §2's prep counts all carry forward from review 1
unchanged and were re-confirmed where rev 2 restated them. §0.3 now quotes the **m = 8 / m = 9, r = 0.5**
column (0.141–0.368 / 0.142–0.372) and states the 0.003 / 0.001 margin at ICC 0.05 and the ICC ≤ 0.02 band
— rev 1's M1 is fully closed, including the point that the ICC bound does not exist today.

### Item 8 — TabPFN: **3 lines, denominator stated, and the live freeze clean on all three**

- `FREEZE_microbe.json`: **8** lines contain `tabpfn`; by node, **2 of 718** leaf values and **6** keys.
  **0 of 8 is a comparator, baseline, reference role or yardstick.** `model.comparators` (7 names),
  `model.pass_refs` (8 × 4 = 32), `model_geo.pass_refs` (8 × 2 = 16) and
  `model_geo.strongest_simple_baseline` (8 of 8) contain none. ✔
- Live freeze: `xgb_v4clr_context` for `log_doc` (0.3976, row `586c2a675664`) and `log_no3` (0.2625, row
  `03fbcb8e02a0`); `xgb_clr_tuned` for `log_cl` (0.2096, row `b0cf60448878`). ✔ All three clean.
- Superseded round-3 §4.1 prints TabPFN on **3** lines (`log_doc`, `log_no3`, and `log_cl | G`). ✔
- Deviations 06 row `7288aa7bf8bf`: `n_targets_changed` 2.0, `extra.changed == ["P:log_doc","P:log_no3"]`. ✔
- Round-4 code: **0** TabPFN references in **5 of 5** files. ✔
- The "undertaking, not yet code" restatement is accurate: no round-4 comparator script exists, so nothing
  reads the freeze. ✔
- The chemtox fragility is now recorded in §4 — see 1c for my assessment and the trace.

### England containment — re-confirmed

`P(England label | this file) = 0` holds, with **no conditional**: §0.1 line 36, §3.4's closing line, and
§6 bullet 1. No England string in any of the 5 round-4 files; nothing under `sentinel/` imports
`microbe_r4`; all 224 rows on `neon_dev/*`; England's scoring hash unchanged at `6f2c66da…` and asserted by
test 13. **§3.4 now enumerates all 7 of item 5's requirements in order** (rev 1 gave 6 of 7 and 5 of 7),
including the "leaves the committed effects as stamped" clause it does not satisfy, and asks for a ruling
rather than asserting compliance. Read against your ruling, §3.4 is **asked-and-now-ruled**, and the
substance already complies through D4-1; the wording change is a clerical follow-up and M3 was right to
leave the artefact stable while under review.

---

## Required before stamping

1. **C1.** Correct the three statements the self-comparison affects: say which comparator population
   §3.2's per-target margins use, reconcile `log_tp` (+0.002 under §3.1's named set, −0.004 under an
   unfiltered query), and make §7's reproduction bullet name its filter. Record that
   `registry_table()`'s protection rests on a `config["arm"]` / `config["model"]` field-name mismatch and
   must be made an explicit allow-list. Add "every comparator query names its experiment allow-list" as a
   sixth part of the approved fix — directory and experiment separation do not address arms that are
   legitimately in `dev/` and `r4a_dev`.
2. **C2.** Tighten §3.3 so a guard reviewer can judge compliance: name the oracle's comparator family;
   say operationally what "with labels from the target release, on the same folds, out-of-fold" means;
   state the bound as a formula and replace "bounds what any vocabulary-invariant model could achieve"
   with the family-scoped, margin-form statement (`margin ≤ oracle − best comparator`); and name items 4
   and 5 of Part 3/C2 as the guard's required properties.
3. **C3, C4, C5.** Say `phi_mode`/`extra_params` are recorded from this revision onward (0 of 274 today);
   fix `8,239,936` → **`8,238,336`** in §0.2 and §2.2; reconcile §3.1's nine names with the eight models
   actually on the cross-release splits (2 named-but-absent, 1 used-but-unnamed).
4. **C6, C7, C8.** One sentence each: the breach sentinel is documentation not detection; the random φ is
   per seed, not per fold; the moment match is marginal-only.

None of these changes a number in §0.1's gate table, none reopens round 3, and none affects England.

---

## Reviewer's closing note

Rev 2 does the three hardest things an author can do: it records the incident it caused rather than
quietly fixing it, it keeps the gate unchanged after watching it fail, and it reports the defect in its own
decisive ablation in terms that make its earlier claim unusable. The one new concern I raise that M3 did
not (C1's self-comparison) exists *because* M3 registered the 224 rows that rev 1 lacked — the fix for one
review finding created the surface for the next. That is the ordinary cost of making things checkable, and
it is the right trade.

**My recommendation stands: stamp rev 2, after the four corrections, as a bounded measurement programme
with no claim available.** Pre-registering a programme whose expected answer is "no" is the right
instrument here, and this file is an honest one.

**Artefact sha256 at the close of this review:
`ab2fcddc40ea5306d47eb84ba0bea01ee7b25d6dd4f1c74b7ebfca46a0703aee`
(2026-12-15T18:01:32-05:00 / 23:01:32Z) — unchanged from the opening verification, mtime 17:50:13 -0500.**
