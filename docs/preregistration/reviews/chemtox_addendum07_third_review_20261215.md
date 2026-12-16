# M4 SENTINEL-Toxin — THIRD independent review of round-3 code-pin entry 07

**Subject:** registry row `01d7045a4a5c`, addendum 07, 55 files, registered 2026-12-08T05:06:44Z, marked PRE-REVIEW.
**Reviewer:** independent reviewer, reporting to the project lead. No workstream membership.
**Commissioned by:** `chemtox_round3_lead_ruling_reissue03_20261215.md` §5.12 (sha256
`1ac0fc40e91c563270500ea9652b56df0a8fed2b3b9acd25d4f70b0c49a3c4a8`).
**Hashes in §1 were computed 2026-12-16T16:24:00Z–16:24:09Z**, after every other measurement in this
file and immediately before the verdict was written. Nothing in the tree was touched between.

---

# VERDICT: **FAIL**

The pin itself is clean — the cleanest of the seven entries, and the drift that ruined the first two
reviews has stopped. F10 is genuinely fixed in the code. But **F4 fails for the fourth consecutive
addendum**, and it fails in a new and worse way than before: the gate now exists, runs, and is
*structurally incapable of refusing anything*, while recording into 286 live registry rows a parity
certificate that is demonstrably false. The pinned `ARMS.assert_parity` still has **zero** reachable
invocations. And the test the workstream offers as proof survives a mutant that restores the exact
original defect.

This is not a drift failure and it is not a dishonesty failure — the workstream's confession in
re-issue 03 is accurate and its process discipline has visibly improved. It is a failure of the fix
itself.

| # | Severity | Finding | Status |
|---|---|---|---|
| C1 | **CRITICAL** | The F4 gate compares quantities that are identical by construction; it cannot refuse any fold | open |
| C2 | **CRITICAL** | The pinned `ARMS.assert_parity` is still never called — `assert_parity_checked: []` in 286 of 286 live gate reports | open |
| C3 | **CRITICAL** | The gate-precedes-the-fit test is a textual index comparison; a mutant restoring the original defect survives 59/59 | open |
| H1 | HIGH | F10's code is right (4/4) but its test is a reimplementation plus a comment grep; two undo-mutants survive 59/59 | open |
| H2 | HIGH | The pinned runner hard-codes the **withdrawn** equal-k MDEs 0.0479/0.0489 as `block_mde_icc1_realised` in 304 live rows | open |
| M1 | MEDIUM | The lead's §3 `icc²` "defect" is **not** a defect; Monte Carlo confirms the implementation | lead to revisit |
| M2 | MEDIUM | The lead's §2 "it is exact" is overstated on the lead's own third table row (+21.7 % vs truth) | lead to revisit |
| M3 | MEDIUM | 23 executed repo modules are outside the 55; 21 are covered only transitively and `validate_codepin` does not follow the chain | open |
| M4 | MEDIUM | `chemtox_mmoe2.validate_codepin` silently skips all 11 `$DATA` entries (re-hashes 44 of 55) | open |
| L1 | LOW | The mmoe2 gate is single-arm and compares nothing (admitted in its own comment) | accepted-as-stated |
| L2 | LOW | The F10 assertions are `>= 1 row`, not counted assertions against a stamped count | open |
| L3 | LOW | `test_the_censored_fraction_..._is_the_68_percent_claim` asserts no 68 % anywhere | open |
| — | PASS | Pin integrity: 55/55 hash-match, file-list sha matches, entry digest reproduces | clean |
| — | PASS | The two rewritten ladder tests are a legitimate behaviour change, not a weakened assertion | clean |

---

# 1. Pin integrity — **PASS** (hashed 2026-12-16T16:24:00Z–16:24:09Z)

Verified with the project's own code, not a reimplementation: `validate_codepin` as defined in each
runner, and the digest convention of `scripts/eval/chemtox_round3_register_codepin_json.py:20-47`.
(There is no `pin_of` in the chemtox tree; `pin_of` lives in `sentinel/models/sonde_r4/pins.py` and
belongs to another workstream. The chemtox pin authority is `validate_codepin`.)

| Check | Result |
|---|---|
| `file_list_sha256` on disk | `8150de84c7f388b8dae972df9d7b09f8a396b0b1c5108c6e0933163943554323` — **MATCH** to the registry row and to the figure in the review brief |
| file-list JSON vs the registry's `extra.files` dict | identical, 55 == 55 entries |
| `codepin_sha256` recomputed by the register script's convention | `948cc38bc3231cda28f48c2475166c7f424171cc2496b2155e5f3fba1e9d1d5f` — **MATCH** |
| `scripts/train/chemtox_round3_p1x.py::validate_codepin` (all 55, repo + `$DATA`) | accepted: `{'row_id': '01d7045a4a5c', 'addendum': '07'}` |
| `scripts/train/chemtox_mmoe2.py::validate_codepin` (44 of 55 — see M4) | accepted: `{'row_id': '01d7045a4a5c', 'addendum': '07', 'n_files': 55}` |
| Independent per-file re-hash, denominator **55** | **55 match, 0 drifted, 0 missing** |
| Transitive pin `chemtox_arch_v2_pins.json` (`e7856862a6a679f7d06e3f43a25652502601a1bddd90fc5b003b0d04382e2454`, itself one of the 55), denominator **34** non-null entries | **34 match, 0 problems** |

**No file the pin covers has changed.** Nothing was written under `sentinel_runs/`, no GPU was
acquired, no registry row was written, and no file this pin covers was touched by this review. No
guard refused anything during this review, so there is nothing to report under that heading.

The one process remark: the file list's own note says *"No file listed here is touched after
registration."* Eight days later that is, for the first time in seven entries, true.

---

# 2. Is the pin list complete? — **PASS with a documented gap (M3)**

I traced what the two runners actually load, by executing each runner module's import block under
`importlib` and reading `sys.modules`, then grepping every in-function import and every by-path
load in the modules so reached.

**41 repo files execute. 18 are among the 55. 23 are not.** Of those 23:

* **21 are covered transitively** by `docs/preregistration/chemtox_arch_v2_pins.json`, which *is*
  one of the 55 and whose own 34 entries all hash-match disk right now. These include the two files
  that matter most here: `sentinel/models/chemtox/arch_v2_arms.py`
  (`264e3bba9aa8c869a6edf76eb9172518f4625d01173a39336f3a46baca103f3e` — the home of
  `assert_parity`, the "pinned authority"), `arch_v2_power.py`
  (`0841903004361e52d0010b8be8e2c38745195e8d0629b0dd7e7c0c01243d4f7a`), and `arch_v2_guard.py`
  (`a19cdadb701dfff85e0b5a332dd4f533ce78ef04a675b0da40ba4b7ee64d959c`, reached by an in-function
  import at `arch_v2_harness.py:264`).
* **8 are covered by nothing**: `sentinel/core/paths.py`, `sentinel/core/registry.py`,
  `sentinel/core/runlog.py`, `sentinel/eval/metrics.py`, `sentinel/eval/bootstrap.py`,
  `sentinel/models/chemtox/__init__.py`, `sentinel/models/chemtox/evaluate.py`,
  `sentinel/data/sources/adore.py`. None of these computes the primary statistic — `micro_rmse` is
  defined at `arch_v2_scorer.py:85`, which is pinned — and treating process infrastructure as
  out-of-scope is a defensible project-wide convention. I flag them for completeness, not as a
  blocker.

Every by-path load is pinned. `round3._spent_ids` (`round3.py:82-93`) reads three files by path —
`chemtox_t1t6_split_v2.parquet` (one of the 55), `prospective.parquet` and
`chemtox_arch_v2_spent_adore_ids_v2.json` (both in `chemtox_arch_v2_pins.json`) — and these are the
inputs to two of F10's four subtractions, so this matters. `ladder_data.py:450` reads
`ecotox_aquatic.parquet` (one of the 55). `arch_v3_aux.py:219` reads `A.CLUSTER_PATH` =
`chemtox_t1_clusters_v2.csv` (transitive). `scripts/eval/chemtox_round3_build_blocks_x.py`, from
which `p1x` imports `exact_mask` by a `sys.path` insert, is one of the 55.

**`features.py` is pinned** (`873dc040521521925bb4c2d26ff5a110b78663331e4ff8d09267770bfa4fdee5`) and
the trace confirms it executes. The previous reviewer's specific finding is closed.

### M3 (MEDIUM) — the transitive chain is never re-hashed at run time

`validate_codepin` re-hashes the 55 direct entries only. It does not open
`chemtox_arch_v2_pins.json` and check the 34 files that document pins by reference. So
`arch_v2_arms.py` — the module whose `assert_parity` the entry's own note calls "the pinned
`ARMS.assert_parity`" — **could be edited mid-sweep and no runner would notice.** It happens to be
intact right now (I checked), but that is a fact about today, not a property of the mechanism.

This has a direct consequence for the lead's own ruling. §3.7 defers the `icc²` question on the
ground that *"`mde_closed_form` is not edited while fits run under pin 07."* **Pin 07 does not cover
`arch_v2_power.py`.** The restriction is sound as an instruction and has no mechanical backing;
`round3.block_power` imports that module at `round3.py:191` and
`scripts/eval/chemtox_round3_declare_blocks_x.py:61-63` computes the stamped MDEs with it.

**Recommendation:** `validate_codepin` should follow one level of the chain — re-hash
`chemtox_arch_v2_pins.json`'s entries whenever that file appears in a pin — or entry 08 should list
the four transitively-pinned modules that execute (`arch_v2_arms`, `arch_v2_power`, `arch_v2_guard`,
`arch_v2_mmoe`) directly.

### M4 (MEDIUM) — the two runners' F8 is not the same F8

`chemtox_mmoe2.py:70-71`:

```python
for rel, want in files.items():
    if rel.startswith("$DATA"):
        continue
```

`chemtox_round3_p1x.py:93-97` has no such branch and checks both roots. **11 of the 55 entries are
`$DATA` paths, so the mmoe2 runner re-hashes 44 of 55 and validates no data file at all** — not the
frozen T7x/T8x blocks, not `ecotox_aquatic.parquet`, not `BLOCKS_X_DECLARED.json`. Both runners
print the same reassuring acceptance. The mmoe2 return value even reports `'n_files': 55`, which is
`len(files)`, not the number it checked.

---

# 3. F4, the parity gate — **FAIL (C1, C2, C3)**

## 3.1 What is genuinely fixed

Two of the three original defects are closed, and I want to be precise about that before taking the
rest apart.

* **The gate precedes every arm fit, in both runners.** Verified by line position in control flow,
  not by text: in `chemtox_round3_p1x.py` the gate block is **269-289** and the fits are at **293**
  (`T2.fit_trident2`) and **307** (`L.fit_ladder`); in `chemtox_mmoe2.py` the gate is **138-155**
  and the fit is at **157**. The brief's cited ranges (270-276, 139-144) are off by a line or two and
  substantively right. `H.ParityBlock().fit(tr)` does run first (p1x:259, and p1x:196 in the smoke
  path), but that is the shared feature-preparation block, identical for every arm, not an arm fit.
* **The four-field comparison no longer needs two parity-bound arms.** `parity_gate` runs its
  row-id / row-cap / column comparison with a single candidate present. That specific original
  defect is gone.

## 3.2 C1 (CRITICAL) — the gate compares a value with itself

`parity.py::plan_arm` (lines 92-99) derives every arm's plan from the *same* inputs by an
*arm-independent* formula:

```python
def plan_arm(arm: str, train: pd.DataFrame, block, *, emb_columns, row_cap=None,
             published_form=False) -> ArmPlan:
    """Derive an arm's inputs **without fitting it**, so the gate can run before any fit."""
    cols = H.feature_columns_for("xgboost_emb", block, emb_columns=emb_columns)
    return ArmPlan(arm=arm, row_ids=train["result_id"].astype(str).to_numpy(), columns=cols, ...)
```

(`sentinel/models/chemtox/parity.py`, sha256
`0d2afa8cc2e686f11cb9fa71380af6b2824c18a14a738b6e21c829371c49120b`.)

The arm name is used for nothing but a dictionary lookup of the label. `"xgboost_emb"` is a literal;
`H.feature_columns_for` (`arch_v2_harness.py:308-319`) is a pure function of `(name, block.names_,
emb_columns)`; the row ids are the raw frame's; and `p1x:269-271` passes `row_cap=None` for every
arm. **All three compared quantities are therefore identical for every arm by construction.** The
only ways `parity_gate` can raise are the two structural errors at its top — empty `plans`, or the
candidate absent from `plans`. No production configuration can trip the drift checks it exists for.

This is not a theoretical point. I ran the real gate against the real arm list on a synthetic
60-study frame, then asked each arm's actual preparation code what it receives:

```
--- what the GATE says each arm will receive (plan_arm) ---
  p1_ladder_A3    n_rows=180  n_cols=39  rowid_sha=203fb5171f56  cols_sha=7956bf2cf535
  p1_ladder_A0    n_rows=180  n_cols=39  rowid_sha=203fb5171f56  cols_sha=7956bf2cf535
  p1_ladder_A1    n_rows=180  n_cols=39  rowid_sha=203fb5171f56  cols_sha=7956bf2cf535
  p1_ladder_A2    n_rows=180  n_cols=39  rowid_sha=203fb5171f56  cols_sha=7956bf2cf535
  p1_ladder_A4    n_rows=180  n_cols=39  rowid_sha=203fb5171f56  cols_sha=7956bf2cf535
  trident2_reimpl n_rows=180  n_cols=39  rowid_sha=203fb5171f56  cols_sha=7956bf2cf535
  GATE VERDICT: PASSED.  assert_parity groups checked = []

--- what each arm ACTUALLY receives (L.prepare_ladder) ---
  p1_ladder_A3    n_obs=120  n_cols=39  cols_sha=7956bf2cf535
  p1_ladder_A0    n_obs= 60  n_cols=39  cols_sha=7956bf2cf535
  p1_ladder_A1    n_obs=180  n_cols=43  cols_sha=2edecdf38dcb   <-- 4 EXTRA COLUMNS
  p1_ladder_A2    n_obs=120  n_cols=39  cols_sha=7956bf2cf535
  p1_ladder_A4    n_obs=120  n_cols=39  cols_sha=7956bf2cf535
```

The mechanism is `ladder.py:341` and `ladder.py:346-349`:

```python
iv = LD.build_intervals(train, collapse_cells=(mode != "A1"), exact_only=(mode == "A0"))
...
if mode == "A1":
    ep_cols = H._endpoint_columns([frame])
    frame = H._add_endpoint_columns(frame, ep_cols, chronic=True)
    cols = list(cols) + list(ep_cols)
```

`ladder.py` sha256 `16ef171da4bba0df37be7990632c1d3d8681bd8c68c01ae20fea5b32d4456ef2`.

### And the live sweep already carries the false certificate

**286 registry rows** under `chemtox_round3_t7x_select`, `chemtox_round3_t8x_select` and
`chemtox_arch_v3_mmoe2` carry an `extra.parity_gate` report. In the most recent (row
`b25b02046211`, 2026-12-15T23:02:27Z) all six arms are recorded with **the same** `n_rows` 112435,
**the same** `row_id_sha256` `87d450bb44f06807`, **the same** `n_columns` 236 and **the same**
`column_sha256` `1218673363c39c2b`. The arms' own `extra.detail` in the very same rows says
otherwise. T7x, by fold, observations actually fitted against the `n_rows` the gate certified:

| fold | A0 | A1 | A2 | A3 (candidate) | A4 | trident2 | **gate certified** |
|---|---|---|---|---|---|---|---|
| F0 | **10,289** | 85,638 | 61,496 | 61,496 | 61,496 | 80,720 | **85,638 for all six** |
| F1 | **9,120** | 69,150 | 50,507 | 50,507 | 50,507 | 64,632 | **69,150 for all six** |
| F2 | **11,879** | 78,116 | 57,743 | 57,743 | 57,743 | 72,988 | **78,116 for all six** |

On F0 the comparator `p1_ladder_A0` is fitted on **10,289** observations against the candidate's
**61,496** — a factor of **6.0** — and the gate whose stated job, quoted verbatim at the top of
`parity.py`, is to *"refuse to score if any comparator sees fewer rows"* recorded 85,638 for both
and refused nothing. `p1_ladder_A1` receives a strictly larger column set and is **not** in
`PUBLISHED_FORM` (only `trident2_reimpl` is, `p1x:40`), so no exemption applies to it; the gate
records 236 columns for an arm that receives more.

**In fairness:** `parity.py`'s own docstring argues that A0's row loss is by design — *"the ablations
A0–A4 exist precisely to vary [the target construction]; A0 drops bound-only observations by
design."* That is a coherent position and may well be the right one. But the module cannot have it
both ways. If row counts are allowed to differ by construction, then comparing the pre-construction
frame's row ids is not a parity check of anything, and the figure written into the registry should
be the arm's realised count with the exemption named — not the candidate's count copied six times
under each arm's name. **As it stands the registry asserts a parity that does not hold.** Whether
the amendment's §3 wording binds post-construction row counts is a lead question; that the gate
currently measures nothing is not.

## 3.3 C2 (CRITICAL) — `ARMS.assert_parity` still has zero reachable callers

`parity.py:140-143`:

```python
bound = {n: r for n, r in records.items() if not r["published_form"]}
if len(bound) >= 2:
    checked[tc] = ARMS.assert_parity(records)      # the PINNED authority, called
```

Groups are keyed by `TARGET_CONSTRUCTIONS` (`parity.py:52-60`), which assigns **a distinct value to
every one of the six arms** in `p1x`'s `ARM_LIST`. Every group therefore has exactly one member,
`len(bound) >= 2` is never true, and `ARMS.assert_parity` is **never called**. In `chemtox_mmoe2.py`
there is one arm and it is passed `published_form=True`, so `bound` is empty there too.

Confirmed in production, not inferred: **`assert_parity_checked: []` in 286 of 286** live gate
reports. The gate's own log line even prints `'none with 2+ bound arms'`.

So the re-review's finding stands verbatim after a fourth attempt: *"`assert_parity` had zero
production callers."* The call site now exists and is unreachable. `p1x`'s module docstring, lines
12-13, still asserts the opposite:

> `* **F4 mechanical parity**: `arch_v2_arms.assert_parity` runs per fold over every parity-bound arm **before any of them is scored**, and the runner refuses the fold on a mismatch;`

`scripts/train/chemtox_round3_p1x.py` sha256
`0567e8635c2dc8970a865956b2a44dc49877d41740631a210f3355ea5ecb69c8`. It runs zero times per fold.

## 3.4 C3 (CRITICAL) — the test offered as proof is textual

`test_f4_every_runner_calls_the_gate_before_fitting` compares **string indices in the file**:

```python
gate = src.index("PAR.parity_gate(")
for fit_marker in ("fit_ladder(", "fit_mmoe2("):
    if fit_marker in src:
        assert gate < src.index(fit_marker), f"{rel}: the gate runs after {fit_marker}"
```

In `p1x` the first `PAR.parity_gate(` in the file is the **smoke-path** call at line 198 and the
first `fit_ladder(` is line 202, so the assertion passes regardless of what the production loop at
269-307 does. See the mutation result MUT-F4-E2 in §5. Likewise
`test_f4_assert_parity_has_a_production_caller` asserts the *string*
`"ARMS.assert_parity(records)"` is present in `parity.py` and the *string* `"PAR.parity_gate("` is
present in both runners. Both are present. Neither is reachable in the first case or effective in
the second. This is precisely "the name appears", and the test's own docstring — *"Greps the
runners, because 'it is wired' has been claimed and been false"* — shows the authors knew a grep was
the weak form and shipped it anyway.

`test_f4_the_gate_calls_the_PINNED_assert_parity` is the most telling of the five. It has to
**overwrite** a plan's label to reach the call:

```python
plans[1].target_construction = plans[0].target_construction   # same group -> must be checked
```

The test documents, in its own fixture, that the production mapping never puts two arms in one
group.

---

# 4. F10 — **the code is right (4/4); the test is not (H1)**

`sentinel/models/chemtox/round3.py:137-143` (sha256
`24856778d5312b6bc3c0daea9ea479d0f44eff490fc68ca2926a2d675516e36b`):

```python
    for name, want_min in (("sealed_arch_v2_blocks", 1), ("spent_prospective", 1),
                           ("spent_adore", 1), ("t2_reserved_classes", 1)):
        got = int(rep.get(f"removed_{name}", 0))
        if got < want_min:
            raise Round3Error(
                f"subtraction {name!r} removed {got} rows; the join is degenerate and the "
                f"exclusion would be a silent no-op (amendment §5, review F10)")
```

**All four of the four named subtractions fail closed.** The earlier reviewer's count of two is
superseded; the current count is 4/4. Each of the four `rep` keys is in fact written upstream —
`removed_sealed_arch_v2_blocks`, `removed_spent_prospective`, `removed_spent_adore` at lines 110-115
and `removed_t2_reserved_classes` at line 118 — so no name is a typo that `rep.get(..., 0)` would
mask; and were one a typo, the `0` default raises rather than passes. The code is correct and
fail-closed. (The brief's cited range 138-144 is one line low; the loop opens at 137.)

**L2 (LOW):** `want_min` is 1 for all four. The amendment promises "a counted assertion"; this is a
non-emptiness assertion. It catches a degenerate join, which is what F10 was about, but it would not
catch a subtraction that removed 3 rows where the stamp expects 83,942.

**H1 (HIGH) — the test does not test it.** `test_f10_every_subtraction_fails_closed_on_a_degenerate_join`
never calls `build_universe` or any other production function. Its behavioural half
**re-implements the loop inside the test body** (lines 171-174) and asserts that the
re-implementation catches zeros. Its only link to production is three substring greps on
`inspect.getsource(R3.build_universe)`: `"review F10"`, `"silent no-op"`, and the four key names —
all four of which also appear in the *subtraction* loop at lines 110-118 and so survive the removal
of the assertion loop entirely. Mutation results in §5 confirm this exactly.

---

# 5. Mutation check

Method: a full `rsync` copy of `sentinel/ scripts/ tests/ docs/ configs/` plus `results/registry.jsonl`
into the session scratchpad, then one fresh `cp -a` of that tree per mutant. **No `chmod` was
performed on any tree at any point** — the pinned code files are already 0664 in the repo (only the
stamped prose documents are 0444), so mutation needs no permission change, and the false-kill
mechanism of the earlier incident cannot arise here. Every mutant was `py_compile`-checked before
its run; one first-attempt mutant produced invalid Python, was reported as such by the compile gate,
was discarded, and was rebuilt as MUT-F4-E2. **Denominator for every run: 59 tests collected**
(17 + 35 + 7).

| Mutant | What it undoes | Result | The single test that failed |
|---|---|---|---|
| `MUT-F4-A-rowid_check_removed` | `if p.row_ids != ref.row_ids:` → `if False:` | **KILLED** 58/59 | `test_f4_parity_gate_refuses_a_comparator_with_a_DIFFERENT_ROW_SET` |
| `MUT-F4-B-rowcap_check_removed` | `if p.row_cap != ref.row_cap:` → `if False:` | **KILLED** 58/59 | `test_f4_parity_gate_refuses_a_different_row_cap_and_different_columns` |
| `MUT-F4-C-column_check_removed` | the `p.columns != ref.columns` branch → `if False:` | **KILLED** 58/59 | `test_f4_parity_gate_refuses_a_different_row_cap_and_different_columns` |
| `MUT-F4-D-pinned_assert_parity_reimplemented` | `ARMS.assert_parity(records)` → a local dict | **KILLED** 57/59 | `test_f4_assert_parity_has_a_production_caller`, `test_f4_the_gate_calls_the_PINNED_assert_parity` |
| **`MUT-F4-E2-gate_AFTER_fit_and_score`** | **moves the production gate block from p1x:269-289 to after `sc = score_exact_only(va, pred)` — the original defect, restored verbatim** | **SURVIVED 59/59** | **none** |
| `MUT-F4-F-gate_removed_from_mmoe2` | mmoe2's `PAR.parity_gate(...)` → `{}` | **KILLED** 57/59 | `test_f4_assert_parity_has_a_production_caller`, `test_f4_every_runner_calls_the_gate_before_fitting` |
| **`MUT-F10-A-raise_removed`** | **`if got < want_min:` → `if False:` — F10's fail-closed deleted outright** | **SURVIVED 59/59** | **none** |
| **`MUT-F10-B-only_sealed_asserted`** | **the loop tuple cut to `(("sealed_arch_v2_blocks", 1),)` — exactly the pre-fix state the re-review found** | **SURVIVED 59/59** | **none** |
| `MUT-F10-C-comment_phrase_removed` | deletes the words `silent no-op` from the comment, behaviour untouched | **KILLED** 58/59 | `test_f10_every_subtraction_fails_closed_on_a_degenerate_join` |

**3 of 9 mutants survived, and they are the three that matter.** MUT-F4-E2 restores the exact defect
the re-review failed twice for. MUT-F10-B restores the exact pre-fix state. And the juxtaposition of
MUT-F10-A/B (survive) with MUT-F10-C (killed) is the clearest statement of the problem available:
**deleting F10's guard is invisible to the suite; deleting two words from F10's comment is not.**

In MUT-F4-E2 the gate ends at source line 313, after the fits at 272 and 286 and after the score at
294 — confirmed by line inspection of the mutant, not assumed from the edit.

The six kills are real kills and show the comparison *function* is tested. The three survivors show
that the *wiring* — which is the entire subject of findings F4 and F10 — is not.

---

# 6. The test claims — **denominators confirmed**

Run in the scratch copy, `CUDA_VISIBLE_DEVICES=""`, 4 threads, `nice 10`, no GPU acquired:

```
tests/test_chemtox_round3_rereview_fixes.py .................            [ 28%]
tests/test_chemtox_ladder.py ...................................         [ 88%]
tests/test_chemtox_arch_v3_foldleak.py .......                           [100%]
============================== 59 passed in 4.04s ==============================
```

**Collected 59. Passed 59, failed 0, skipped 0, errored 0.** Per file: 17/17, 35/35, 7/7 — the
claimed counts exactly, confirmed by `--collect-only` as well as by the run. The twelve red tests
the re-review found are green. I cannot independently confirm the *reason* given for their redness
("the helper predated the new key columns") without the pre-fix helper, which the single squashed
commit `c848fab` does not expose; I confirm only the current state.

## The two deliberately rewritten ladder tests — **legitimate, not weakened**

Both move the MATC row into its own `test_id` so that F3's new supersession rule does not fire:

```python
frame = pd.concat([_rows([("NOEC", -6.0, ""), ("LOEC", -5.0, "")], test_id="T1"),
                   _rows([("MATC", -5.5, "")], test_id="T2")], ignore_index=True)
```

(`tests/test_chemtox_ladder.py`, sha256
`a5bfa93a882bc854bfafc0f696b3ceecd8c0ad58bc9f228833690581ad818c9c`.)

**Judgement: a legitimate behaviour change.** The reasoning:

1. The *fixture* changed, not the assertion. `test_A0_drops_bound_only_observations` still asserts
   `len(full) == 2 and len(a0) == 1`, and additionally
   `a0.report["dropped_as_bound_only_A0"] == 1` and `a0.censored_fraction() == 0.0`. That is a
   stronger assertion than a bare length comparison, not a weaker one.
2. Under the new F3 semantics the old fixture no longer *contains* the thing under test: a MATC
   inside its own cell's bracket supersedes that bracket, so there would be no bound-only
   observation left for A0 to drop. Keeping the old fixture would have left the test passing
   vacuously on a frame that no longer exercises A0. Moving the MATC out preserves the subject.
3. The behaviour that was removed from these two tests is asserted elsewhere, and in both
   directions: `test_f3_matc_supersedes_its_own_cells_bracket_but_not_another_tests` asserts
   `matc_superseded_its_bracket == 1`, `len(iv) == 1` and `kind[0] == "exact"` for the same-test
   case, and `== 0`, `len(iv) == 2` for the other-test case. Net coverage increases.

**L3 (LOW), noticed in passing:** `test_the_censored_fraction_is_reported_and_is_the_68_percent_claim`
asserts only `0.0 < iv.censored_fraction() < 1.0`. Nothing in it tests a 68 % claim. The name
promises what the assertion does not deliver; on a three-row synthetic frame it could not. Rename
it or give it the figure.

---

# 7. The lead's two rulings of 2026-12-15 — **one correct, one wrong**

Both checked against `sentinel/models/chemtox/arch_v2_power.py` (sha256
`0841903004361e52d0010b8be8e2c38745195e8d0629b0dd7e7c0c01243d4f7a`, pinned transitively — see M3),
and against Monte Carlo under the module's own error model. Ruling file sha256
`1ac0fc40e91c563270500ea9652b56df0a8fed2b3b9acd25d4f70b0c49a3c4a8`.

## 7.1 §2, "the realised MDE is EXACT" — **substantially CORRECT; the word "exact" is overstated on the lead's own third row (M2)**

The lead is right about the thing that was at issue. `mde_closed_form` (lines 140-156) takes the
per-unit sizes themselves:

```python
    var_sum = float((f * (1.0 + (icc ** 2) * (f - 1.0))).sum())
    return (z_two_sided(alpha) * rmse_level * math.sqrt(1.0 - rho * rho)
            * math.sqrt(var_sum) / n)
```

No mean unit size enters. I re-derived the variance from the module's model and it is right:
`Var(D_i) = 4s⁴(1−ρ²)` and `Cov(D_i,D_j) = 4s⁴·icc²·(1−ρ²)` for two rows in a unit, giving
`SD(d) = s√(1−ρ²)·√(Σ n_u(1+icc²(n_u−1)))/N`, which at `icc = 1` is `s√(1−ρ²)·√(Σn_u²)/N`. The
lead's arithmetic reproduces exactly: on `[3]×440` I get `0.04887422` and by hand `0.04887422`
(delta `0.00e+00`); on `439×1 + 1×500` I get `0.54637589` and by hand `0.54637589`. **The
workstream's hedge was indeed unnecessary and the lead was right to withdraw it.**

But `mde_closed_form` also contains a delta-method step, stated in the module's own docstring at
line 49: `RMSE_A − RMSE_B ≈ (MSE_A − MSE_B)/(2s)`. That approximation is not exact, and the lead's
flat "**It is exact**" does not survive the lead's own third table row. Monte Carlo of the *actual*
paired RMSE difference at `icc = 1`, 60,000 realisations, `z·SD`:

| size vector | `mde_closed_form(icc=1)` | MC `z·SD(actual RMSE_A − RMSE_B)` | ratio |
|---|---|---|---|
| equal, k = 3, U = 440 | 0.04887422 | 0.04885911 | 1.0003 |
| **439 × 1 plus one × 500** | **0.54637589** | **0.44910185** | **1.2166** |
| T7x-shaped: 459 units, 1,353 rows, mixed | 0.04807190 | 0.04807245 | 1.0000 |

So: **on the vectors that actually bind — T7x and T8x, which are near-equal — the closed form is
exact to four decimal places and the lead's §2.3 conclusion stands without qualification.** On the
skewed vector the lead chose to dramatise the point, the closed form overstates the true MDE by
21.7 %. The direction of the lead's argument is unaffected (the equal-k assumption still understates,
still makes the bar look easier), but the illustrative −91.055 % is itself an artefact of an
approximation the ruling calls exact. **S2(a)'s basis of 0.0480 / 0.0491 is sound.** I would amend
only the unqualified word, to "exact in its treatment of unequal unit sizes".

## 7.2 §3, "`design_effect` uses `icc²`, not `icc`" — **the observation is TRUE; the inference is WRONG (M1)**

The observation is confirmed at `arch_v2_power.py:125-131`:

```python
def design_effect(unit_sizes: Iterable[int], icc: float) -> float:
    """``1 + icc**2 * (nbar - 1)`` on the mean unit size. 1.0 at icc = 0."""
    ...
    return 1.0 + (icc ** 2) * (nbar - 1.0)
```

`design_effect([3]*440, 0.5)` returns **1.5** where `1 + icc(nbar−1)` gives **2.0**, exactly as §3.5
says. `effective_units` divides by it. `mde_closed_form` does not call either — §3.6 is right about
that too.

**But `icc²` is the correct design effect for this statistic, and the module says so.** Lines 63-66,
which the ruling does not mention:

> `Note the design effect carries ``icc**2``, not ``icc``: the statistic is built from *squared* errors, and the within-unit correlation of squared errors is the square of the within-unit correlation of the errors (``Cov(a_i^2, a_j^2) = 2 icc^2`` for standard normals correlated at ``icc``).`

That derivation is right. The `icc` parameter is defined at lines 12-13 as the intra-class
correlation of the *errors*. The quantity being averaged is `D_i = eA_i² − eB_i²`, whose within-unit
correlation under the module's jointly-normal model is `icc²`, not `icc`. Kish's `1 + icc(n̄−1)`
applies to the mean of a variable whose own within-unit correlation is `icc`; it is the wrong
textbook formula here.

Monte Carlo settles it. `[3]×440`, 120,000 realisations each, same model:

```
MC SD(d) at icc=0.5 = 0.017619;  at icc=0.0 = 0.014402
realised design effect = (SD05/SD00)^2 = 1.4966
   icc^2 form 1+icc^2*(nbar-1) = 1.5000      icc form 1+icc*(nbar-1) = 2.0000
closed form MDE icc=0.5 = 0.034559;  z*MC = 0.034534   (ratio 1.0007)
```

**The statistic's realised design effect is 1.4966. The implementation returns 1.5000. The
"conventional" formula would return 2.0000 and would be wrong by 34 %.**

Therefore, plainly, with line numbers:

* **§3.5 is wrong** to call the implementation "anti-conservative" and to say it "understates the
  variance inflation". It states the variance inflation correctly, at `arch_v2_power.py:131`. It is
  the conventional formula that would *over*state it here.
* **§3.7 is wrong** to bar the icc-0.5 figures. 0.0340 and 0.0348 are the correct icc-0.5 MDEs under
  the module's own model — my MC puts the icc-0.5 MDE at 0.034534 against the closed form's 0.034559
  for a T8x-shaped vector. They need no caveat beyond naming the error model, and there is no defect
  to resolve "under its own test and review".
* **§3.6 is right**, and so §2 is unaffected either way.

The ruling's own Lesson says *"the code is the specification of what was computed; the prose is a
claim about it."* The lead read `design_effect`'s body and not the twelve lines of the module
docstring that derive it. I note this in the same spirit the lead applied to the workstream: an
author's — or a reviewer's — account of a weakness is evidence to test. I tested it; it does not
hold.

---

# 8. H2 (HIGH) — the pinned runner records the withdrawn equal-k MDEs

`scripts/train/chemtox_round3_p1x.py:354` writes into every development row:

```python
                       "block_mde_icc1_realised": (0.0479 if track == "T7x" else 0.0489),
```

0.0479 and 0.0489 are the **equal-k figures that re-issue 03 §2 withdraws** and that the lead's §1.2
accepts as withdrawn. The stamped realised figures are **0.0480** and **0.0491**. The key is named
`..._realised`. In the live registry, by exhaustive count:

| track | value recorded | rows |
|---|---|---|
| T7x | 0.0479 | **154 of 154** |
| T8x | 0.0489 | **150 of 150** |

Every T7x and T8x development row under pin 07 carries a superseded figure under a field name
claiming it is the realised one. For T8x this is the difference between an apparent 2.2 % margin on
the 0.05 committed effect and the true 1.8 % the lead's §2.4 names as "not robust to anything". The
numbers are also hard-coded literals in the runner rather than read from
`BLOCKS_X_DECLARED.json`, which is in the pin for exactly this purpose
(`5acc032e852011b0bcbd4b31c9cb5a0487e05d1c9ed8cea06f9e026eb6e356c8`) and which
`scripts/eval/chemtox_round3_declare_blocks_x.py:61-63` computes from the frozen sizes.

No claim rests on these rows and they are pre-review, so this is recoverable by an erratum plus a
fix in entry 08 — but it must not reach the FREEZE, which §2.3 of the ruling says records the
realised figures.

---

# 9. What is required before entry 07 can be stamped

In order of necessity. Items 1-3 are blocking.

1. **Make the gate measure the arms.** `plan_arm` must derive each arm's plan from that arm's own
   preparation path — `L.prepare_ladder(train, block, emb_columns, mode)` for the ladder modes and
   the equivalent for `trident2_reimpl` and `mmoe` — not from one arm-independent call to
   `H.feature_columns_for("xgboost_emb", ...)`. Then decide, and have the lead rule, which
   differences are exemptions by design (A0's row loss, A1's endpoint columns) and name each one in
   the report rather than overwriting it with the candidate's value.
2. **Make `ARMS.assert_parity` reachable, or stop claiming it is called.** Either the pinned checker
   is given the group it needs (A2/A3/A4 share an interval construction in substance even if their
   `TARGET_CONSTRUCTIONS` labels differ), or the entry's note, `parity.py`'s docstring and
   `p1x`'s docstring lines 12-13 are corrected to say that it is not called in production. Writing
   "called" for a fourth time is not available.
3. **Replace the three surviving-mutant tests with executing ones.** The gate-ordering test must
   observe the order of *calls* — a monkeypatched `parity_gate` and `fit_ladder` that append to a
   list, asserted on a one-cell smoke run — not `str.index`. The F10 test must call
   `build_universe` against a tiny synthetic ecotox parquet with one subtraction set made
   degenerate, four times, and assert `Round3Error` each time. Both should be re-checked against
   MUT-F4-E2, MUT-F10-A and MUT-F10-B, which are reproducible from §5.
4. **Fix `block_mde_icc1_realised`** to read the declared figures, and file an erratum for the 304
   rows that carry the withdrawn ones.
5. **Close the pin chain** (M3): either have `validate_codepin` follow `chemtox_arch_v2_pins.json`,
   or list `arch_v2_arms.py`, `arch_v2_power.py`, `arch_v2_guard.py` and `arch_v2_mmoe.py` directly
   in entry 08. This is also what would give the lead's §3.7 editing restriction a mechanical basis.
6. **Align the two `validate_codepin` implementations** (M4) so the mmoe2 runner stops reporting
   `n_files: 55` after checking 44, and make the `$DATA` skip either deliberate-and-documented or
   gone.
7. **L2** — give the four F10 assertions stamped minimum counts instead of `>= 1`. **L3** — rename or
   complete the 68 % test.

## What the lead should take back

* §2's "it is exact" → "exact in its treatment of unequal unit sizes"; the third table row's
  −91.055 % rests on a delta-method step that overstates the true MDE there by 21.7 %. The binding
  T7x/T8x figures and S2(a)'s basis are unaffected and correct.
* §3.5 and §3.7 should be withdrawn. `icc²` is right for this statistic, is derived in the module at
  lines 63-66, and is confirmed by Monte Carlo at 1.4966 against the implementation's 1.5000. There
  is no icc² defect and the icc-0.5 figures need no restriction.

## What is genuinely good, and should be said

The pin does not move — 55 of 55 intact eight days on, against a history of five consecutive
drifting entries. The data dependencies are all pinned, directly or transitively, including the
three by-path loads feeding F10. `features.py` is pinned and the previous finding is closed. F10's
code is correct on all four subtractions. The ladder-test rewrites are honest and net-additive.
Re-issue 03's erratum is specific, unflattering and accurate, and §1's table of what was claimed
against what was true is the most useful document this workstream has produced. The remaining
failure is narrow: the workstream fixed the thing it could grep for and did not fix the thing the
grep was standing in for.

---

**Reviewer's note on method.** All hashes in §1 were computed 2026-12-16T16:24:00Z–16:24:09Z, after
every other measurement here, and the verdict was written immediately after. Pin verification used
the project's own `validate_codepin` from both runners plus the digest convention of
`scripts/eval/chemtox_round3_register_codepin_json.py`; no digest convention was invented. All test
runs and all nine mutants ran in scratch copies under
`/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/`, at 4
threads and `nice 10`, with `CUDA_VISIBLE_DEVICES=""`. No GPU was acquired; GPUs 4 and 5 were left
to the live sweep. No file under `sentinel_runs/` was written, no registry row was written, no file
covered by pin 07 was modified, and no tree was `chmod`-ed. This file is the only thing this review
wrote, staged 0664 and unstamped.
