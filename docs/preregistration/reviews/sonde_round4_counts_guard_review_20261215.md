# Independent review — M1 SENTINEL-Sonde round 4: the RQ4-1 exact-G counts guard (2026-12-15)

**Reviewer:** independent reviewer (AI-assisted), reporting to the project lead. No workstream.
**Subject:** `sentinel/data/newsite_counts.py`, `scripts/data/sonde_r4_newsite_counts.py`,
`tests/test_sonde_r4_newsite_counts.py`, code-pin entry v5, against round-4 amendment §2 refusals 1–8 and lead ruling
`13a381d9c627` (F1–F4) + erratum `ed19854a69e4`.
**Author's brief under review:** `reviews/sonde_round4_rq41_counts_guard_review_request_20261215.md`.

## VERDICT: **FAIL** — 3 blocking defects, 2 required-before-run, 4 minor, 2 informational.

The verdict is **not** a judgement that the work is poor. Everything the author offered as evidence is true as
stated and I reproduced all of it: the pin delta is purely additive, 37 of 37 tests pass, the mutants I re-ran are
killed, the M17 skip clause is gone, no stale v5 artefact exists, and the guard has never been run. The author's own
five "push hardest" items are real and honestly posed. **FAIL** is for three things the artefacts do, independent of
the brief:

1. **The vacuity trap is not closed** for the case that matters. Demonstrated, not argued: a hourly tier holding
   1 of 3 pinned site files is accepted with no refusal. The amendment requires refusal when the observed count
   "differs from the expected count"; the implementation's "expected" is its own first observation.
2. **A reserved site ID reaches a git-tracked log** on the error path that ruling F3 *requires* to propagate.
   Demonstrated: pyarrow's unopenable-file message embeds the full file path, and the prescribed driver's
   `TrainingRun` writes exception text to `TRAINING_LOG.md`.
3. **The counts run performs no code-pin check**, alone among round-4 scripts, so the module that does all the work
   is sha-verified by nothing at run time.

All three are small, local fixes — a few lines each, no redesign. None has produced a wrong number, because nothing
has run. Re-review after the fixes should be quick.

---

## 0. Provenance of this review

**Hashes computed at 2026-12-15T16:41:26−05:00, immediately before this verdict was written**, in
`/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM` on branch `v2-rebuild`. Identical to the values measured at
`16:23:01−05:00` before the review began: nothing moved under me.

| sha256 | mode | size | path |
|---|---|---|---|
| `ec7c275a252e42f6fe99a8cdf8784ed7a94eec463489f95d0a389525fc16e4ed` | 0664 | 16,078 | `sentinel/data/newsite_counts.py` |
| `d70defb32598e7f4c3749c19204d90e7ab840109b0351f94dd972b03962028ad` | 0664 | **5,398** | `scripts/data/sonde_r4_newsite_counts.py` |
| `51197b5868c97d4f62f1fa2213ea0db4fd2de053d3c3a17797f4bbc954ad6f69` | 0664 | 21,170 | `tests/test_sonde_r4_newsite_counts.py` |
| `03abf757bf10f39b7a33e94bf7162e2330508abbbf9199ed03392a9e8c682526` | 0664 | 6,037 | `sentinel/data/newsite_guard.py` |
| `54ff8e80adc517eaba45ba6d30788ea94be6d98e93f92332784f35be5223b713` | 0444 | 14,656 | `docs/preregistration/sonde_round4_code_pins_v5.json` |
| `f209b936e95622ba3619557a255fe7b76fa0e7c4f99add328f99b00dadca961e` | 0444 | 38,594 | `docs/preregistration/sonde_round4_amendment.md` |
| `8e52babd528a63fe264140f13d2e6c0a144b0f289066b04b8009f2f96c7df5ad` | 0444 | 6,942 | `…lead_ruling_counts_guard_20261215.md` (row `13a381d9c627`) |
| `3a33f253c60ab58438bb76514f4f8068aed48d036ddd29e00db8d0bd989f830f` | 0444 | 2,450 | `…lead_ruling_counts_guard_20261215_erratum.md` (`ed19854a69e4`) |
| `4b1a5f113923da1d299ffedc24157f31d453a717b403cff1b3c5392a9f0e97bc` | 0664 | 13,484 | the author's review brief |

**Review tree.** Everything executable was run in a scratch copy rebased on the current pin:
`/shared/data03/bcheng/review_m1_counts_20261215/tree`, `rsync`'d from the repo at 16:28, the four pinned files
re-hashed inside it and identical to the table above. Every run asserted the imported module's `__file__` lay inside
that tree before collecting a single test. The mutation workspace (`tree.mut`) was removed after the run; the module
had been restored byte-identical first.

**Hygiene.** No GPU: `CUDA_VISIBLE_DEVICES=` on every call, no lock file read or written, GPUs 4/5/9 untouched.
4 threads, `nice -n 10`. `/` stayed at 79 GB free. **The real tier was never read, listed, stat'd or chmodded by
this review**; no `processed/sonde_newsites` path appears in any command I ran. `python -B -I` throughout, via
scripts, never `python -c`.

---

## 1. What I verified, and how

### 1.1 The pin delta (brief §8) — **CONFIRMED, exactly as claimed**

Measured with the project's own functions (`sentinel.models.sonde_r4.pins.pin_of`, `.verify_entry`, `.sha256`), never
a reimplementation:

- `n_pins` v4 = **71**, v5 = **75**; **4 added, 0 removed, 0 of the 71 shared keys changed** (dict-equality on each
  shared record, not just its sha).
- The four added keys and their pinned shas are exactly the four files in §0's table, each equal to its on-disk
  sha256 as `pins.pin_of(key, "file")` measures it.
- **All 75 pins re-measure correctly: 0 of 75 mismatch or error.** (Denominator 75.)
- `pins.verify_entry()` → entry `sonde_round4_code_pins_v5.json`, entry sha
  `54ff8e80adc517eaba45ba6d30788ea94be6d98e93f92332784f35be5223b713`, **row `1b8e090db2fb`**, 75 pins.
  `verify_entry(must_pin=…)` passes for each of the three staged files. `verify_entry(v4)` correctly refuses:
  "code-pin entry row `a8a97fa77505` is superseded".
- Registry: exactly **one** `M1-sonde` / `sonde_r4/code_pins` / `code_pins_v5` row —
  `1b8e090db2fb`, `n_pins = 75.0`, `extra.pre_review = true`, `supersedes = a8a97fa77505`, 2026-12-15T21:18:06Z. The
  earlier `code_pin_entry_v5` rows in the registry are **M6-hydromet**, a different experiment; they are not an M1
  duplicate.
- `sentinel/data/newsite_guard.py` enters only via the import closure and **is unchanged from its stamped content**:
  it is git-tracked and clean (`git status --porcelain` empty), and `git show HEAD:sentinel/data/newsite_guard.py |
  sha256sum` = `03abf757bf10f39b7a33e94bf7162e2330508abbbf9199ed03392a9e8c682526`, identical to disk.
- The amendment's pin is unchanged: v5 pins it at `f209b936e956…`, which is its sha on disk (§0).

### 1.2 Tests (brief §4) — **37 of 37, reproduced**

In the scratch copy, `pytest 9.1.1`, `python 3.11.17`, `-p no:cacheprovider -p no:randomly`:

- `--collect-only -q` → **37 collected** (denominator 37). I counted the source independently: **23 test functions**,
  of which two are parametrised with 10 and 6 cases, so 21 + 10 + 6 = 37.
- Full run: **37 passed, 0 failed, 0 errored, 0 skipped, 0 xfail, 0 xpass**, exit code 0, 5.43 s.
- Module origin asserted inside the run:
  `/shared/data03/bcheng/review_m1_counts_20261215/tree/sentinel/data/newsite_counts.py`.

### 1.3 Mutants (brief §4) — **8 of 8 re-run mutants killed; the harness is honest**

I re-ran 7 of the author's 20 in my own copy with my own harness (no `-x`, so every killing test is visible), plus
one mutant of my own. Denominator 8; **8 KILLED, 0 SURVIVED**; `restored: true`; the mutated module's path was
asserted on every run; **the scratch tree was never chmodded writable**.

| mutant | verdict | killed by |
|---|---|---|
| M16 whole-file read | KILLED | `test_item1_every_parquet_read_carries_an_allow_listed_projection` |
| M20 read count not compared | KILLED | `test_f1_a_file_that_vanishes_only_during_the_loop_is_refused_not_skipped` |
| M21 blanket `ArrowInvalid` catch | KILLED | both F3 tests |
| M18 empty snapshot accepted | KILLED | `test_f1_an_empty_or_short_snapshot_is_refused` |
| M19 snapshot count not compared | KILLED | `test_f1_an_empty_or_short_snapshot_is_refused` |
| M15 provisional kept | KILLED | `test_counts_equal_the_stamped_hourly_path_on_the_mean_column` |
| M10 snapshot compare dropped | KILLED | `test_item8_a_change_to_any_tier…`, `test_f1_a_file_vanishing_mid_run…` |
| **RV1 (reviewer)** `missing = True or …` | KILLED | both F3 tests |

On the author's three disclosures (brief §4, my brief item 7):

- **No `startswith("M17")` skip clause remains.** `mut_counts.py`
  (`76e18b072c24756b4bc0349b6c77393c25373d2415e7f85425ff2f6490ab6407`) contains exactly one `startswith`, and it
  parses pytest's `FAILED` lines: `[l for l in r.stdout.splitlines() if l.startswith("FAILED")]`. No name-based skip
  exists, and the harness cannot report a third state: `rc == 1 → KILLED`, `rc == 0 → SURVIVED`, anything else →
  `"rc=N"`, so a collection error cannot masquerade as a kill.
- **The 20/20 is after the fix.** `mut_counts5.log` has 20 `"mutation"` lines and 20 `KILLED`, including
  `"M21 blanket ArrowInvalid catch (F3)"`; `mut_counts4.log` has 19 and no M21 (pre-rename); `mut_counts.log` and
  `mut_counts2.log` show the earlier 15- and 16-mutant states, one with a `SURVIVED`. The disclosure matches the
  logs it points at.
- **No stale v5 was ever registered.** Exactly one `sonde_round4_code_pins_v5.json` on disk (0444, 14,656 B, written
  16:18:06 local), exactly one registry row for it, and the only `M1-sonde` row anywhere after 16:00 local today is
  that row. No `.tmp`/`.bak` pin file exists.

### 1.4 The guard has not been run — **CONFIRMED**

`docs/preregistration/sonde_round4_counts_authorisation.json`: **absent**.
`$RUNS/sonde/round4/newsite_counts_runs.jsonl`: **absent** (the whole `round4` run directory does not exist).
`$RUNS/sonde/looks/`: **absent**. Registry rows matching `sonde_r4/newsite_counts`: **0 of 105,807**. The guard also
touches nothing in the scorer path: the only `newsite_guard` names it uses are `TIERS`, `ROOT`, `LIST`,
`LIST_SHA256`, `LOOK_DIRS`; `_enforce`, `unlock_in_process`, `open_site` and `content_sha256` appear only in prose.

### 1.5 G's binding, and the numbers behind it — **CONFIRMED**

- `BOUND = "rows_ge30"` and `main()` refuses before `count_block` is reached:
  `if rule != BOUND: raise SystemExit(f"the authorisation must name g_definition = {BOUND!r} (lead ruling F4); got
  {rule!r}")`, with `rule = auth.get("g_definition")` and `auth = {}` when the record is absent — so a missing record
  gives `None` and refuses. Ruling 11 satisfied.
- The other two readings are computed and carried as
  `extra["descriptive_definitions"] = {d: "descriptive, not the bound definition of G" for d in DESCRIPTIVE}` with
  `DESCRIPTIVE = tuple(r for r in RULES if r != BOUND)` = (`rows_ge1`, `planning_395d_0p25yr`). Ruling 12 satisfied.
- `G_MIN = {"temp_c": 34, "spcond_uscm": 36, "do_mgl": 53}` matches amendment §2 verbatim ("T needs G ≥ 34, SC G ≥ 36,
  DO G ≥ 53").
- **I re-derived the window arithmetic from the stamped path, not from the guard's test.** `sonde_r3/hx_data.py`:
  `ref_end[i, j] = int(np.flatnonzero(np.isfinite(z))[0] // 24) + 730`, `REF_EMBARGO_DAYS = 42`, and
  `tgt = (ti[:, None] + 1) * 24 + np.asarray(LEADS_H)[None, :] - 1`. The guard's `site_var_counts` uses
  `ref_end = a // 24 + WINDOW_DAYS`, `first_issue = ref_end + GAP_DAYS`, `tgt = (days + 1) * 24 + LEAD_H - 1` with
  `WINDOW_DAYS, MIN_DAYS, GAP_DAYS, LEAD_H = 730, 365, 42, 72`. **The convention is the stamped one.** The
  `MIN_DAYS` test (`np.unique(in_w // 24).size < MIN_DAYS` over the first 730 days from the first observed hour) is
  equivalent to `ref_window_hourly_clim`'s `days_obs < min_days` over `slice(a, a + days*24)`.
- Local standard time, verified against the sha-pinned list myself (denominator **729**): the list's sha256 is
  `6200a77cbdb0bb7963e6373a962374a764a6577bd7b945a42530a2b2e4e8b720`, equal to `NG.LIST_SHA256`; tz histogram
  **EST 293, CST 193, PST 193, MST 45, AKST 3, AST 2 = 729**, and **0 tz values absent from `TZ_OFFSET_H`**. The
  author's figure is exact.
- Populations, from `sonde_newsites_tiers_v2.json`: `hard` 85, `legacy` 46, `hard ∩ legacy` = **0**, so the driver's
  `primary` recomputes to **644** and `S1b` to **598**, matching the amendment and the tiers file.
- `huc[:4]` is a true HUC4: the list's `huc` lengths are 12 (673), 8 (55) and 4 (1) — all zero-padded, so the prefix
  is never truncated mid-field. **The primary population spans 115 distinct HUC4 units**, so G ∈ [0, 115] against
  thresholds 34/36/53. Worth the lead knowing before a number lands.

### 1.6 Refusals 1–8, read as behaviour rather than as names present

- **1 (projection).** `check_projection` refuses `None`, empty, any non-`str`, and anything not `time_utc` or
  `ALLOW.fullmatch`; it also requires `time_utc` present. Called statically in `count_block` **and** inside `_read`
  before `pq.read_table`, and the post-read equality check
  `if list(tab.column_names) != cols: raise CountsRefused` makes it binding. The projection spy test proves every
  real `read_table` call carried an allow-listed `columns=`.
- **2 (hourly only).** `check_tier` and `site_path` refuse `dv`, `daily_iv`, `../hourly`, `hourly/`, `HOURLY`, `""`.
- **3 (no footer object).** Exactly one `pq` call in the module and it is `read_table(path, columns=cols,
  use_pandas_metadata=False)`. The AST test bans `{ParquetFile, read_metadata, read_schema, metadata, statistics,
  schema, row_group, ParquetDataset, dataset}` over every `ast.Attribute.attr` and `ast.Name.id` and asserts
  `calls == ["read_table"]`; it passes. A second test completes a run with `ParquetFile`, `read_metadata`,
  `read_schema` and `ParquetDataset` all patched to raise. **See M3 below for the one place footer-derived text does
  escape — through the driver, not the module.**
- **4 (no per-hour return/write).** The return is per-(site, variable) ints, bools and ISO dates plus aggregates; the
  only new files in a run are `lock_log.jsonl` and the ledger, asserted by set difference, and neither contains a
  site ID.
- **5 (pinned sites only).** Every path is built from the sha-pinned dict. The no-listing test patches `os.listdir`,
  `os.scandir`, `Path.iterdir`, `Path.glob` and `Path.rglob` to raise for any path under the block root and the run
  completes. The only enumeration in the module is `looks.glob("*/CLAIM.json")`, outside the block.
- **6 (authorisation).** Record must exist, must not be writable (`st_mode & 0o222`), must pin the script sha, and
  the ledger must hold fewer runs than `authorised_runs`. Tested through all four refusals plus a re-authorisation.
  **See m6 below.**
- **7 (no open claim).** Verbatim definition, checked before the ledger write and again before every file.
- **8 (snapshot).** By-name `os.stat` of mode/size/`mtime_ns` for every pinned site across all three tiers plus
  sha256 of `manifest.json` and `integrity.parquet`, before and after, compared by dict equality; just-in-time
  0400 → read → 0000 in a `finally`; straggler relock first; `sites/` left 0300. All verified by test, and M10/M11
  mutants confirm the comparisons are load-bearing. **See M2 below for what the snapshot does not catch.**

### 1.7 What the guard does NOT discharge (brief §5, my item 8) — **disclosed plainly, in all four places**

The amendment says "**It is NOT a content hash, and is disclosed as such here and beside any counts row.** It detects
a change of mode, size or mtime and would not detect a content change preserving all three"
(`f209b936e956…`). The module says the same in capitals at lines 36–38 of
`ec7c275a252e…`: "**THE SNAPSHOT IS NOT A CONTENT HASH** (lead ruling F1): it detects a change of mode, size or
mtime and would not detect a content change preserving all three. Authoritative content verification stays with the
look's own scorer under its claim; this check does not discharge it." `count_block` returns
`"snapshot_is_not_a_content_hash": True`, and the row's own note in `d70defb32598…` reads "The content check was an
os.stat snapshot, NOT a content hash (lead ruling F1)". Nothing anywhere implies a content check. This is exactly
right and I would not change a word.

---

## 2. Findings

### BLOCKING

#### **M1 — The counts run performs no code-pin check. It is the only round-4 script that does not.**

`sentinel/models/sonde_r4/pins.py` states the rule: "A run proceeds only if the newest entry still matches every
listed object, pins the run's own script, and has its registry row". Four round-4 scripts obey it —
`scripts/eval/sonde_r4_stack_screen.py:54`, `sonde_r4_gbm_es_forecast.py:40`, `sonde_r4_diag_blend.py:42`,
`sonde_r4_diag_gbm_vs_hx.py:95`, each `pin = pins.require(__file__)`. `scripts/data/sonde_r4_newsite_counts.py`
(`d70defb32598…`) does not import `pins` at all; its imports are `registry.log_result`, `runlog.TrainingRun` and
`newsite_counts`.

Consequence: the authorisation record hashes **only the driver** (`a.get("script_sha256") != _sha(script_path)`), so
**`sentinel/data/newsite_counts.py` — which performs every refusal and every count — is sha-verified by nothing at
run time.** An edit to it between the lead's stamp and the run is undetected, and the registered row carries no
`codepin_row`, so the number cannot be tied back to reviewed code. For the one row that round 4 may never recompute,
that is the wrong place to drop the project's own pin rule.

**Fix:** `pin = pins.require(__file__)` at the top of `main()`, before `count_block`, and put
`pin["entry_sha256"]`/`pin["codepin_row"]` in the row's `extra`. Four lines, matching the other four scripts.

#### **M2 — The vacuity trap is closed against zero, not against "fewer than expected". A partial tier is accepted.**

Ruling `13a381d9c627`, clause 3: "The snapshot derives its expected file list from the **sha-pinned site list** and
**refuses if the observed count is zero, or differs from the expected count**." The amendment repeats it verbatim.

What is built: `snapshot()` refuses `n == 0`, and refuses `n != expect_hourly` — where `expect_hourly` is supplied by
`count_block` as `n_expect = sum(1 for k in before if k.startswith("hourly/"))`, i.e. **the count the first snapshot
itself observed**. The module's docstring says so openly ("a count differing from `expect_hourly` (the first
snapshot's count)"), so this is a reading, not a slip — but it means the first snapshot is checked against nothing
except `> 0`.

**Demonstrated, in a synthetic block in my scratch area** (3 pinned sites, hourly files present for 1):

```
PROBE3 partial tier (1 of 3 pinned hourly files): NO REFUSAL. n_files_read = 1
       n_hourly_files_expected = 1  per_site_var keys = [(site, 'do_mgl'), (site, 'spcond_uscm'), (site, 'temp_c')]
```

No refusal; counts computed from a third of the block. The same hole covers the other two tiers more widely: both
snapshot calls `continue` on `FileNotFoundError` with no floor at all for `dv` and `daily_iv`, so an entirely absent
tier is invisible to refusal 8's "every pinned-site file across all three tiers".

Why this is blocking rather than theoretical: G is the number of HUC4 units with ≥ 30 scorable rows, and a missing
file contributes zero. The failure is **one-sided and silent** — a half-mounted or partially-deleted tier yields a
smaller G, and §2.6 then applies "mechanically" to drop a variable from the Holm family. The counts row is the
record that fixes G before any fit; it must not be computable on an unknown fraction of the block.

**Fix:** make the expected hourly count come from somewhere other than the same observation, and refuse otherwise.
`integrity.parquet` is readable by the amendment's own account ("it holds per-site row counts") and the pinned site
list has 729 entries, so either an `n == len(sites)` assertion (if every pinned site has an hourly file) or a
lead-recorded expected count in the authorisation record will do. I deliberately did not read `integrity.parquet` to
settle which, because that is the tier. The lead should say which number is authoritative; the guard should then
refuse when it does not see it.

#### **M3 — A reserved site ID reaches `TRAINING_LOG.md` on the error path that ruling F3 requires to propagate.**

Ruling 9: "the guard never logs or re-raises it". Amendment refusal 1: "The error text lists the file's column names
and types, which is schema text carrying no values, and the guard never logs or re-raises it". The driver's own
docstring: "No site ID is written anywhere: not in the row, not in the run record, not in a file."

Three measured facts compose into a breach:

1. `_read` ends `if not missing: raise` — correct, and required by ruling 8.
2. pyarrow 26.0.0's message for an unopenable file **contains the path, hence the site ID**. Measured on a corrupt
   file I created in my own scratch area, named like a site:
   `ArrowInvalid: Could not open Parquet input source '/…/99000123.parquet': Parquet magic bytes not found in
   footer. …` → `CONTAINS THE SITE ID 99000123 -> True`. The missing-field message likewise lists every column name
   and type (`No match for FieldRef.Name(nope_n) in temp_c_mean: float | temp_c_n: int16 | …`), as the ruling notes.
3. The driver runs `count_block` inside `with TrainingRun(...)`, and `sentinel/core/runlog.py:86–88` does, on any
   exception: `self.notes.append(f"{exc_type.__name__}: {exc}")` and `self.notes.append("traceback tail: " + …)`,
   then appends the record to `TRAINING_LOG_JSONL` (`logs/training_runs.jsonl`) and `TRAINING_LOG_MD`
   (`TRAINING_LOG.md`) — the latter **git-tracked, and pushed to GitHub and HF**.

So the first corrupt or unreadable new-site file writes a reserved site ID into the repository. The breach fires
exactly when something goes wrong, which is when nobody is watching the log format.

Bounding it honestly: `reserved.preclaim_audit` scans the registry and, under `RUNS_ROOT`, only `data_info.json` and
`*.json` files whose names contain `run` or `manifest`. `TRAINING_LOG.md` and `logs/training_runs.jsonl` are under
`REPO_ROOT` and are not `.json`, so **the leak would not block the look** — the amendment's `preclaim_audit` worry is
satisfied. The leak is still a leak, and it is the one thing the block exists to prevent.

**Fix (driver-side, keeps ruling 8 intact):** wrap `count_block` so that a propagating read error is re-raised
without pyarrow's text — e.g. catch `Exception`, raise
`CountsRefused(f"read error on pinned site {k} of {n} ({type(e).__name__}); text withheld (refusal 1)") from None`,
and let the guard's own `CountsRefused` messages (which name no site) pass through. Add a test that plants a
path-bearing `ArrowInvalid` and asserts no site ID appears in what the driver raises or logs.

### REQUIRED BEFORE THE RUN

#### **M4 — The `KeyError` arm of the F3 catch is not narrowed at all.**

```python
    except (pa.ArrowInvalid, KeyError) as e:
        missing = isinstance(e, KeyError) or any(                        # narrowed (lead ruling F3): ONLY this case
            f"No match for FieldRef.Name({c})" in str(e) or f"{c!r} not in schema" in str(e) for c in cols)
```

The comment claims "ONLY this case". For `ArrowInvalid` that is true and well tested. For `KeyError` it is false:
`isinstance(e, KeyError)` short-circuits the condition, so **any** `KeyError` raised anywhere inside `pq.read_table`
becomes "variable absent". Demonstrated against the pinned module:

```
PROBE2 _read() with a non-absence KeyError -> None (None == silently treated as variable absent)
```

(planted `KeyError("filesystem handler registry lookup failed")`). And the arm is dead for its stated purpose: in
pyarrow 26.0.0 a missing column raises `ArrowInvalid`, not `KeyError` —

```
PROBE1 missing column -> pyarrow.lib.ArrowInvalid : No match for FieldRef.Name(nope_n) in …
```

So the branch cannot help, and can only convert a failure into a zero — the precise thing ruling 8 forbids. The test
suite plants a different `ArrowInvalid` (two of them) but **never a `KeyError`**, and the mutation set has no mutant
isolating this arm: my RV1 (`missing = True or …`) died only because it also collapses the `ArrowInvalid` arm. The
current code *is* the mutant that would survive.

**Fix:** drop `KeyError` from the `except` tuple (preferred, since pyarrow 26 does not raise it here), or require the
missing column name in `str(e)` for it too. Add `test_f3_a_non_absence_KeyError_is_not_swallowed`.

#### **M5 — `sonde_newsites_tiers_v2.json` is neither pinned nor sha-checked, while the driver claims it is.**

`scripts/data/sonde_r4_newsite_counts.py` line 36:

```python
TIERS_V2_SHA = "cee6b019"          # prefix pinned in the round-3 amendment §2.2; the full sha is checked at pin time
```

`TIERS_V2_SHA` is **never referenced again** in the file, and `docs/preregistration/sonde_newsites_tiers_v2.json` is
**not among v5's 75 pins** (I listed every key; the only `docs/` pins are the two plans, the plan review, the round-3
and round-4 amendments and ruling 01). So "checked at pin time" is not true of any pin that exists. Meanwhile
`tiers["hard"]` and `tiers["legacy"]` define the 644 primary and 598 S1b populations whose HUC4 units *are* G.

Nothing is wrong today — the file's sha256 is `cee6b01947d12c76fadecc49cdac7031f68d32289717a42272fa9f4ec15476b1`
(prefix matches) and the populations recompute to 644 / 598 / 0 overlap — but the guarantee is absent, not merely
untested. Contrast the site list, which *is* properly bound: `pinned_sites` refuses unless `_sha(list_path) ==
list_sha256`, and that sha matches `NG.LIST_SHA256`.

**Fix:** add the tiers file to the pin entry **and** assert `_sha(TIERS_V2).startswith(TIERS_V2_SHA)` (or the full
sha) in `main()` before the row is built. Either alone is weaker than the site list's treatment.

### MINOR

**m6 — `authorise()` hashes the path it is handed, not the script that is running.** `authorise(auth_path,
script_path, ledger)` computes `_sha(script_path)`; `script_path` is whatever the caller passes
(`Path(__file__).resolve()` in the driver). Any other caller passing the driver's path satisfies refusal 6 while
bypassing the driver's `g_definition` check and writing a row of its own choosing. The threat is a careless wrapper,
not malice, but it is the project's own "the check measured a different object" pattern. **Fix:** compare against
`sys.argv[0]` / `sys.modules["__main__"].__file__`, or move the `g_definition` check into `count_block` so the binding
travels with the enforcement.

**m7 — amendment item 8's per-event lock log is not implemented, because refusal 4 forbids it.** The amendment says
"Each unlock and relock goes to `lock_log.jsonl`". The module writes **one** aggregate record per run, in the
`finally`: `{"action": "counts_jit", "n_files": n_read, "relocked_stragglers": relocked, "auth_sha256": …}`. A
per-file record would have to name the file, i.e. a site ID, which refusal 4 and the "no site ID in either record"
rule forbid. M1 resolved a genuine conflict between two clauses of the same section and resolved it the right way —
but silently, and it is not in the brief's deviations. **Ask the lead to record the resolution** (or to require an
index-keyed per-event log, e.g. "file 7 of 729", which breaks neither clause).

**m8 — two arithmetic slips in the brief's own record.** (a) §2's table gives the driver as **5,215** bytes; the file
at the stated sha `d70defb32598…` is **5,398** bytes. The sha is right and the pin matches it, so nothing downstream
is wrong: the driver's mtime (16:16:49) precedes the v5 pin write (16:18:06), so the docstring edit was pinned, and
the size column is simply stale by 183 bytes. The brief is the identity record the lead stamps; its size column
should match its sha. (b) §4's refusal→test map understates the parametrised counts — item 1 is listed as "6 cases"
but is 10 on disk, item 2 as "`dv`, `daily_iv`" but is 6 cases. The headline 37 is correct and I reproduced it; the
per-row counts are not.

**m9 — the test fixture leaves undeletable trees on `/`.** The teardown walks `tmp_path` chmodding files, but
`os.walk` cannot descend a 0300 `sites/` directory, so the files inside stay 000 and the directory stays 0300;
pytest's `rm_rf` then fails. One run of this suite emits **7,264 PytestWarnings** ("error removing … Directory not
empty"), and `/tmp/pytest-of-bcheng` now holds **1,630 `garbage-*` trees, 85 MB**, on a filesystem at 98% (79 GB
free). Not a correctness issue; it is noise that hides real warnings and residue on the constrained volume. **Fix:**
in the teardown, `os.chmod(dp, 0o700)` the `sites/` directories before iterating, i.e. chmod the directory first and
the files second.

### INFORMATIONAL

**i10 — the `_SITE` regex is not load-bearing, and two functions bypass it.** `site_path` checks membership before
`_SITE.fullmatch`, so the regex never fires (all 729 `site_no` values are 8–15 digits: lengths 8×417, 9×25, 10×25,
13×1, 15×261, all digits). `snapshot()` and `relock_stragglers()` build `root / t / "sites" / f"{s}.parquet"`
directly from the dict keys without going through `site_path`, so a hostile key would reach `os.chmod` — unreachable
while the list is sha-pinned to `6200a77cbdb0…`, and worth one line of defence if the list is ever regenerated.
Note also that `relock_stragglers` runs **before** the first snapshot, which normalises every mode to 000, so the
snapshot's mode component only ever detects changes made *during* the run — which is the stated threat, so this is
correct as designed, not a gap.

**i11 — the ledger-before-read ordering (the author's push point 1) is better than the brief fears, and one line
would close the rest.** Measured order in `count_block`: projection → tier → list sha → authorisation (incl. run
count) → open claim → straggler relock → first snapshot (incl. the vacuity refusal) → **ledger write** → reads →
final snapshot comparison → read-count comparison. **Every pre-read refusal already precedes the ledger write**, and
`test_item7_an_open_look_claim_refuses_the_run` asserts the ledger does not exist after a refusal. What still burns
an authorised run is a failure during or after the reads — including the `_local_hours` `KeyError` the brief flags
(unreachable today: 729 of 729 `tz` values are covered, verified above). Validating `tz` coverage against
`TZ_OFFSET_H` alongside `check_projection`, before the ledger write, costs one line and removes the author's point 2
entirely. I agree with M1 that this should be the lead's call, not a unilateral change.

**On the author's push point 4 (parity test scope), which the brief is right to doubt.**
`test_counts_equal_the_stamped_hourly_path_on_the_mean_column` compares the guard's `(_n > 0, ~_prov)` mask against
`H.hourly_series(..., f"{v}_mean", f"{v}_prov", ...)`'s `isfinite`, which is a real and useful check of the mask.
But the test then **re-implements the window arithmetic inline** — `ref_end = int(np.flatnonzero(np.isfinite(x))[0]
// 24) + 730; days = np.arange(ref_end + 42, T // 24); tgt = (days + 1) * 24 + 71` — so the part that decides G is
compared with a copy of its own formula, not with the stamped scorer. The parity argument therefore does **not**
transfer to the window logic on the test's own strength. It happens to be correct: I re-derived it from
`sonde_r3/hx_data.py` (§1.5) and the constants agree with the stamped path. The lead should know that this
agreement rests on a reviewer's reading of `hx_data`, not on an executed comparison, and that `issue_days` — used
only by the descriptive planning rule — may differ from the stamped path at the end of the axis, where the guard
truncates with `tgt < T`.

---

## 3. What the lead should do

1. **Do not stamp this revision.** Fix M1, M2, M3 (and M4, M5, which are as cheap), re-pin as v6, and send the diff
   back. None of the fixes touches the design; they total perhaps 25 lines.
2. **Rule on M2's expected count** before M1 implements it: `len(sites)`, a number derived from
   `integrity.parquet`, or a number written into the authorisation record. The guard should refuse if it does not
   see that number, for the hourly tier and, if the lead wants refusal 8 enforced as written, for the other two.
3. **Rule on m7**, the conflict between "each unlock and relock goes to `lock_log.jsonl`" and "no site ID in either
   record".
4. **Note for the record that the §2 gate still stands.** Nothing in this review is an argument for starting fits:
   no authorisation record, no ledger, no counts row, and 0 of 105,807 registry rows mention
   `sonde_r4/newsite_counts`. The lead's refusal of the development-fit carve-out is unaffected by this FAIL, and
   the correct response to it is a 25-line fix, not a narrowing of the gate.
5. **Credit where due.** The disclosures in brief §4 and §6 are exactly what they should be: M16 and M20 are
   disclosed as having survived first, the M17 skip clause is disclosed as an inflation-by-omission and its removal
   is verifiable in the logs, and the "not a content hash" limitation is stated in the module, the amendment, the
   return value and the row's note. Three of my five findings (M2, M3, M4) live in places the brief itself pointed
   at as the hard ones. That is a brief written to be checked rather than believed.

---

## 4. Addendum, 2026-12-15T16:45−05:00: pin v5 was superseded by v6 while this review was in flight

Noticed at 16:45 local, after §0's hashes were taken and this verdict written. `docs/preregistration/
sonde_round4_code_pins_v6.json` (0444, 15,686 B, sha256
`7649c7be5fc7edc9af5988c2c5018696c3a677752b10b3fea63040835de18d30`, written 16:43:33 local) was registered as row
**`eceff11633a9`** (`sonde_r4/code_pins`, `code_pins_v6`, `n_pins = 78`) at 2026-12-15T21:43:33Z, **superseding
`1b8e090db2fb`**. Measured with the project's own functions:

- v5 → v6 is **+3 keys, −0, and 0 of the 75 shared records changed** — the three added keys are the unrelated E1
  forecast path (`sentinel/models/sonde_r4/gbm_forecast.py`, `tests/test_sonde_r4_gbm_forecast.py`,
  `scripts/eval/sonde_r4_e1_byte_check.py`).
- **All four counts-guard files are pinned in v6 at exactly the shas reviewed here**
  (`ec7c275a…`, `d70defb3…`, `51197b58…`, `03abf757…`), and their on-disk shas are unchanged (re-measured 16:45:15).

**Nothing in this review's subject matter changed; only the pin row of record moved.** Two consequences for whoever
reads this next: (a) every finding, quote and sha above still describes the files now pinned by v6; (b) re-running
`pins.verify_entry()` today returns v6 / `eceff11633a9`, and `verify_entry(sonde_round4_code_pins_v5.json)` now
raises "code-pin entry row `1b8e090db2fb` is superseded" — that is the pin machinery working, not this review going
stale. The fixes for M1–M5 should be pinned as v7 against v6, not against v5.

---

*Review staged at 0664, unstamped, not chmodded 0444. No workstream file was edited. Hashes in §0 computed at*
*2026-12-15T16:41:26−05:00, immediately before this verdict was written, and re-measured unchanged at*
*2026-12-15T16:45:03−05:00 immediately after it. The mutation workspace was confirmed byte-identical to the pinned*
*module and then deleted.*
