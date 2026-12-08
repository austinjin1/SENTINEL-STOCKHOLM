# Second verification: M6 code-pin entry v7 (G1c-Ta, option A)

**Date:** 2026-12-08. Clock readings during the check (`date`): 16:09:21 and 16:19:53 EST.
**Reviewer:** an independent reviewer, commissioned before K2 may count G1c-Ta.
**Method:**
- Read-only: hashing, JSON and registry reads, `ps`, and log reads.
- The prescribed pytest command, run twice.
- No data loading, no fitting, no registry write.
- Nothing under `$DATA/raw/uk_ea` or `$DATA/processed/uk_ea_ecology` was opened, listed or hashed. Neither v6 nor v7 lists either.

**Why this file name.** The commissioned path `reviews/hydromet_r3_codepin_v7_verify_20261208.md` was already taken by a review the lead had stamped (0444, sha256 `8f211c502472464e…`, row `93de086ec460`). I left it untouched (finding 1).

**Entry:** `docs/preregistration/hydromet_round3_code_pins_v7.json`, sha256 `384503b2195b57a3f4c79ab117c0457d79eed18a3d283f384dfd68e2f0c95263`, 0444, row `ac9431fafc3a`.

## Verdict: **PASS WITH FIXES**

**The code passes.**
- v7 is v6 plus 15 files, and no v6 file changed.
- `InstGBMTa` is the frozen `InstGBM` except for its third interaction column.
- The wrapper runs the pinned runner unchanged, and the class swap stays inside its own process.
- G1c-Ta is D24 plus option (A): nothing outside D24 enters.

**The fixes** concern the record that K2's G1c-Ta count rests on (finding 1) and the fact that no code enforces the gate (finding 2). Neither needs a code change to G1c-Ta.

## Findings

**1. High: the stamped v7 verification records times later than its own writing.**
- **The file:** `reviews/hydromet_r3_codepin_v7_verify_20261208.md`.
  - mtime 16:07:12 EST; ctime 16:07:35 EST, when it was made 0444.
  - The lead stamped it in row `93de086ec460` at 21:07:35Z, "on verification PASS".
- **What its text says:**
  - Line 3 gives the review window as "16:03–16:25 EST". That starts before v7 was registered (16:04:24) and ends about 18 min after the file was written.
  - Line 9 says "every pinned hash matching the disk at 16:10".
  - Line 91 gives the R1 start as "about 16:03". The worker log `logs/cpu_queue_w3.log` and `ps` both give 16:04:50.
- **The same reviewer's second record disagrees.** The ops review (`reviews/hydromet_r3_v7_ops_verify_20261208.md`, line 3) gives its own window as 16:07–16:11.
- **Its substance holds.** Its technical statements agree with this review wherever I checked them.
- **But it is not a reliable record.** As a record of checks done when it says they were done, it cannot be relied on.
- **Fix, before K2 counts G1c-Ta:**
  - a new lead stamp of v7 that cites a verification with a consistent record (this file);
  - a deviations entry that records the discrepancy.

**2. Medium: no code enforces the G1c-Ta condition on K2, and K2's launcher is unpinned.**
- **What K2 checks.** `scripts/eval/hydromet_r3_k2.py:40-47` checks only the latest entry and that the files exist.
- **What it reads unchecked.** It reads every `pred_scored.npz` (:65-71) without checking a registry row or a recorded hash for the file.
- **The launcher.** `$RUNS/hydromet/round3/launch/k2_waiter.sh` was written at 16:08:40, after v7, and is not pinned. It runs `hydromet_r3_k2.py --register` once the three GBM selections log `rc=0` (:11-23).
- **Consequence.** With finding 1's stamp in place, G1c-Ta enters K2 automatically.
- **Why it matters beyond G1c-Ta.** K2 scores every model on the cells that all models predict (`r3/k2.py:24-33`), and G1c-Ta is one of the comparators (`hydromet_r3_k2.py:26`). G1c-Ta's predictions therefore bear on every model's J_T and on the decision.
- **Fix:**
  - hold the waiter until finding 1 is resolved;
  - pin `k2_waiter.sh` and deviations 07 in the next entry.

**3. Low: selection does not check where each candidate came from.**
- **What it checks.** `scripts/eval/hydromet_r3_gbm_select.py` cannot run on incomplete candidates. It requires:
  - all nine named `.npz` files on all six folds (:44-47);
  - the fold's site order (:56-58);
  - every candidate's JSON, with a single thread count (:61-64).
- **What it does not check:**
  - each candidate's `code_pin_entry_sha256`;
  - for G1c-Ta, the `interaction` key in the members' records.
- **What it does not record.** It records no hash of the `pred_scored.npz` it writes (:75-76).
- **Today's state:**
  - G2c R2 holds 4 candidates made under v6 and is resuming under v7. This is harmless: v7 changes no v6 file.
  - G1c-Ta cannot fall back to the frozen class, because the frozen class cannot be built on G1c-Ta's inputs.
- **Fix.** The script is pinned, so the fix goes in the K2 report: list each candidate's entry, and G1c-Ta's `interaction`, from the candidate JSONs.

**4. Low: deviations 07 states the identity loosely, and nobody has measured it on the pool.**
- **The identity.** The product equals `f_srad_wm2_m1` for 0 ≤ srad ≤ 1.2·rso, is 1.2·rso above that, and is 0 where srad < 0 (`gso_mt/solar.py:48-50`). There, rso is at least 1 W m⁻² and the cloud ratio is clipped to [0, 1.2].
- **The wording.** `gbm_c_ta.py:13` states this correctly. Deviations 07, D37 (line 86), drops the lower bound.
- **No measurement on the pool.** No record gives the share of round-3 pool cells where the clip binds.
- **Fix.** Report that share in the next deviations entry. It needs only the srad and solar arrays, no labels.

**5. Low: two test assertions are vacuous on the fixture, and the wrapper has no test.**
- **The NaN check** (`tests/test_hydromet_r3_gbm_c_ta.py:67`) is vacuous: the fixture's srad is finite and at least 5 everywhere (`gso_mt/synthetic.py:37`).
- **The clip-branch assertions** (:64-66) set no minimum number of rows. A fallback to `f_srad_wm2_m1` is caught only if some fixture rows clip.
- **The wrapper.** Its non-smoke path was first exercised in production: R1 at 16:04:50, where it verified v7.

**6. Low: in rows_counted, one check can pass vacuously and one is self-declared.**
- **Vacuous path.** The Q-hat equality passes when both sides are None (`hydromet_r3_rows_counted.py:117-119`).
- **Self-declared check.** `written_by == "lead"` (:82) is a flag that the caller passes to `scripts/lead/stamp_prereg.py` (:45-50).
- **Writable records.** Its records under `gates/` are 0664.
- **No effect on the two registered rows** (check 5 below).

**7. Low: queue edge cases.**
- **Stop threshold.** The stop rule truncates the load: `int(load5) > 80` stops a job only from 81.0 (`cpu_queue_worker.sh:31, 81`; v2 :36, 86).
- **Non-atomic writes.** Candidate files are not written atomically (`hydromet_r3_loro_gbm.py:136-140`). If the extra slot's SIGTERM (`cpu_queue_worker.sh:82`) lands during a write, the candidate is left broken:
  - the runner then skips it (:109);
  - the worker counts it (:32);
  - selection fails loudly, on a bad zip or a missing JSON.
- **Consequence.** The queue could stall; nothing reaches K2 silently.

## What was verified

**1. Entry integrity**
- **Hashes.** All 163 listed files have their listed sha256 today: 0 mismatches, 0 missing.
- **Roots.** `$DATA/` and `$RUNS/` resolve to `~/STOCKHOLM/sentinel_data` and `~/STOCKHOLM/sentinel_runs` (`core/paths.py:21-22`). The queue launchers set no `SENTINEL_DATA` or `SENTINEL_RUNS`.
- **v6 inside v7.** v6's 148 files are all in v7: 0 lost, 0 changed.
- **Additions.** The 15 added files are exactly `added_to_previous_entry`, and `previous_entry_sha256` is v6's sha256 (`0d370046…`).
- **Row `ac9431fafc3a`:**
  - it records `entry_sha256` `384503b2…` and supersedes `52df55ada722`;
  - `pre_review` is true, the value is 163 and `n_added` is 15;
  - it was written by `hydromet_r3_code_pins_v7.py`, whose sha256 `c716349b…` equals its pin.
- **Frozen pin script.** `hydromet_r3_code_pins.py` is unchanged (`a7be0675…`).
- **Closure.** It grows only by:
  - `r3/gbm_c_ta.py`, in both the runtime and the AST closure;
  - `gso_mt/synthetic.py`, in the AST closure only, through the new test. `closure_runtime` excludes it, as `gso_mt/runner.py:188-189` requires.

**2. `InstGBMTa` against the frozen `InstGBM`** (`gbm_ref.py:244-306`)
- **`__init__`** (`gbm_c_ta.py:43-48`) sets the same attributes as the frozen one (:247-250). `ix` holds (tmax, tmin); `ix_srad` holds (cloud ratio, clear-sky).
- **`x3`** (:50-53) keeps the frozen order [tmax, tmin, srad substitute], in float32.
- **`design` and `mean_over`** (:55-57, :64-77) are the frozen methods (:252-254, :284-296), with `x3` in place of `base[:, self.ix]`.
- **Block width.** The block is the frozen `hour_block` (:89-95): 4 + 4×3 + 1 = 17 = `N_EXTRA`. `mean_over` fills a block of exactly `G.N_EXTRA` columns.
- **`fit`** only adds `info["interaction"]`, after the frozen fit has run (:59-62). That key is not in `SCORE_KEYS`, so the candidate JSONs keep it.
- **Inherited paths.** `at`, `refit` and `_xyw` are inherited. They, and every predict path (`gbm_ref.py:359, 383, 517`), reach the columns only through `design` and `mean_over`.
- **The identity holds by construction:**
  - the solar channels are computed from srad in `solar.py:48-50`;
  - srad is the same site-cell forcing channel as `f_srad_wm2_m1` (`gso_mt/data.py:505-506`);
  - in the r3 path, `rtd.py:61-64` subsets `load_v2_train`'s pool, and `subset` slices `forc` and `solar` with the same index (`data.py:376, 381`);
  - at lag 0, `f_srad_wm2_m1` is `trailing(w=1)`, which is the same-day value (`features.py:36-37, 43-59, 105-110`);
  - `schema_featureset` takes the first F site-cell channels (`schema_gbm.py:36-41`).
- **`installed()`** (:80-89) refuses to install over another patch and restores the frozen class in `finally`, so on exit, on error and on `SystemExit`.
- **Construction.** `InstGBM` is built only at `gbm_ref.py:408`, through the module-global name. No code on the r3 path checks its type with `isinstance` or `type`. `extra_names` is used only by round-2 code.
- **`MemberCache`** (:59-82). Cache keys carry no class, but each cache belongs to one variant and fold.
  - The six G1c-Ta `cache/` and `cand/` directories hold 0 files: the v6 runs failed at the first construction.
  - joblib pickles a member by its class path, so a cached member reloads as `InstGBMTa`.
- **Inputs.** G1c-Ta's inputs are exactly D24's, through `restrict_ta` (`gbm_c.py:52-53, 62-64`, reached at :72-73).

**3. The wrapper** (`scripts/train/hydromet_r3_loro_gbm_ta.py`)
- **Entry check.** It calls `verify_entry` with `must_pin` = [the wrapper, `r3/gbm_c_ta.py`, the runner] (:48). `pins.py:69-85` also requires every listed hash to match and a non-superseded `pre_review` row.
- **The runner.** It loads the runner from its pinned path and runs it unchanged (:56-58, :74-75). The runner's argv carries `--variant g1c_ta`, the seed, the budget, the folds, and `--entry` and `--smoke` when given (:69-71).
- **The runner's own checks still apply:** its pin check (`hydromet_r3_loro_gbm.py:74-75`), threads, member cache, rc 75 and K4 ledger.
- **The swap stays in one process:**
  - the queue runs the wrapper for `g1c_ta` and the plain runner for the other variants (`cpu_queue_worker.sh:70-74`);
  - the plain runner never imports `gbm_c_ta`;
  - none of the 49 existing G1c and G2c candidate JSONs has an `interaction` key in its member records.
- **R1 under v7:**
  - it started at 16:04:50, 26 s after the entry was written;
  - its `inst_interaction.json` cites v7 (`384503b2…`, row `ac9431fafc3a`) and the pinned module, wrapper and runner hashes;
  - the real-data smoke at 08:37 used the same three hashes.

**4. Tests**
- **Result.** The prescribed command ran twice and gave `.....`, exit code 0. `pyproject.toml` adds `-q` through `addopts`, which hides the summary line.
- **They are non-vacuous on four points:**
  - they reproduce the v6 `ValueError` (:44-49);
  - they check the identity on more than 1000 rows (:62-63);
  - they run the production path, `gbm_c.fit_candidate` into `GBMRef.fit`, and check the member class, `interaction` and the block width (:70-84);
  - they compare `mean_over` with `design` (:87-95), and check restore and refusal (:98-107).
- **Gaps:** see finding 5.

**5. `scripts/eval/hydromet_r3_rows_counted.py`**
- **It implements D31 and ruling D3-4.** It requires:
  - the C1 row: present, not superseded, passing, with a matching record (:68-78);
  - both lead stamps, with their files unchanged (:79-90);
  - the v6 entry row (:91-95);
  - per fold: exactly one current seed-0 `pre_review` row under v6, `DONE`, `pred_scored.npz`, and the C1-checked Q-hat (:100-122);
  - no runner of the arm running (:134-136).
- **Rows `b6b9332f5209` and `56af72d137a7`:**
  - their records hash to the sha256 the rows record (`5253301b…`, `9936f889…`);
  - the 18 listed rows are the only rows of those arms, each current, seed 0, `pre_review` and under v6;
  - all 18 Q-hat hashes are non-null and equal the C1-checked ones;
  - all 18 `pred_scored.npz` files are unchanged;
  - the conditions still hold today.
- **The check scripts are the pinned ones.** The provenance-check and rows-counted scripts have the sha256 their rows record, and v7 pins exactly those.

**6. CPU queue**
- **No fold runs twice at once:**
  - a claim is atomic under `flock`, and the claimed line leaves the queue (:33);
  - a line returns only after its process exits (:80-88), and an inherited line only after the inherited PID exits (:38-43);
  - the queue holds 13 lines, none duplicated;
  - the logs show no two runs of the same fold at once, including the two orphans (G1c R1, G2c R5).
- **rc 75.** Six rc-75 exits each went back to the head and resumed.
- **Start thresholds** are exact:
  - v1's extra slot starts below 60 (:48);
  - v2 checks that `START_BELOW` is an integer and uses it (v2 :26-27, :53);
  - `ps` shows w3 running with arguments `1 55`.
- **Stop threshold:** see finding 7.
- **Selection readiness.** The readiness check (:53-61) counts `.npz` files, but selection itself requires the exact nine names and every JSON. Mixed entries: see finding 3.
- **Selection is never stopped by the load rule:** it runs in the foreground.

**7. D24 and contamination of K2**
- **G1c-Ta's columns** are D24's: `f_tmean_c_*`, `f_tmax_c_*`, `f_tmin_c_*`, the anomaly, `f_dosat_air_m7`, `f_solar_*`, the statics and the calendar.
- **Its hour block** is the hour × [tmax, tmin, cloud ratio × clear-sky], plus the kind flag.
- **The rest:** no stacks, no Q-hat, 4 threads, grab form.
- **Nothing stray reaches K2.** Selection and K2 read neither the smoke root nor the v6 progress files.
- **Nothing exists yet:** no G1c-Ta registry rows, no G1c-Ta candidate files.
- **Not verified here.** The ops review (`reviews/hydromet_r3_v7_ops_verify_20261208.md`, written 16:13:56) reports a K2-blocking finding on Pc-Q. It is outside v7's G1c-Ta scope.
