# SENTINEL-Orbit: test-isolation re-check of the M2L comparator tests (incident I-1, option (i))

- **Reviewer:** independent reviewer (AI-assisted).
- **Date:** 2026-12-14, 21:13 EST, from `date`.
- **Earlier review:** `orbit_r3_m2l_comparators_review_20261214.md` (PASS, `19872b65`). That review noted that `test_write_needs_passed_dry_run` relied on the script's guards alone to keep it away from the real output.

## Files

| File | sha256 | Status |
|---|---|---|
| `tests/test_orbit_r3_m2l_comparators.py` | `d463e3a671e9eb9c1c6f00c9d55a0eb7e80eb28f74535276cb43f3283ba9450d` | New; replaces `aa3fb67c`. **62 passed** under the audit hook (`sentinel2` env, real roots read-only, 0 writes refused). |
| `scripts/adhoc/orbit/orbit_r3_m2l_comparators.py` | `2dd186941ffc522b0d02ea4f31060dafa03fa461922b186fc8003102dfab9cd9` | **Unchanged** (verified) |
| `sentinel/models/orbit_v3/cmp_bundle_l.py` | `1d484327f3f8c6baa03a60a68ccdf5ec0270a3208a7e5cf813fbba47d1027596` | **Unchanged** (verified) |

## Verdict: PASS — the isolation finding is closed

**The change.** `diff aa3fb67c d463e3a6` adds exactly two things: a `_tree_state` helper and one autouse fixture `_isolate`. No test body changes. `_isolate` does three things:
1. it redirects `paths.RUNS_ROOT` and `S.OUT_REAL` into `tmp_path`;
2. it replaces `sentinel.core.registry.log_result` with a function that raises;
3. after each test, it asserts that the real `comparators_L` tree is unchanged: relative path, size and mtime_ns of every file.

The three tests that assert `not S.OUT_REAL.exists()` now check the redirected path, so they pass again now that the real bundle exists.

**Why no test can reach a real write.**
- **The bundle directory is the only write target.** The script writes nothing but files under its output directory `out`, either `OUT_REAL` or `--out`. It writes no registry row (docstring line 50; no `log_result` call) and nothing under `docs/`.
- **`out` resolves to tmp in every test.** Under the fixture, `OUT_REAL` is in tmp. Every `--out` passed by a test is `tmp_path`.
- **Real paths are only read.** The remaining real paths are K2's selection files and k2.json, the comparator member files and the O42 csv. The audit hook recorded these as reads only; each is sha-checked by the script.
- **A registry write would fail loudly.** It would hit the raising `log_result`, and `REGISTRY_PATH` is untouched only because nothing writes it.

**Mutants.** I ran 6 of my own, in a scratch copy only (`atlas/tree14`, I-2 rule). The full file ran (no `-x`) under the audit hook with the **real** `SENTINEL_RUNS`. After each mutant I compared the real bundle tree against a snapshot taken before (path, size, mtime).

| Mutant | Result | Writes refused | Real bundle |
|---|---|---|---|
| C1 `--expect-dry-run` check off | killed (`test_write_needs_passed_dry_run`) | 0 | unchanged |
| C2 dry run "passed" check off | killed (`test_write_needs_passed_dry_run`) | 0 | unchanged |
| C3 `--write --out` refusal off | killed (`test_write_needs_passed_dry_run`) | 0 | unchanged |
| C4 dry-run scratch guard off | killed (`test_dry_run_never_under_runs`) | 0 | unchanged |
| C5 code pin off | killed (`test_write_requires_code_pin_first`) | 0 | unchanged |
| C6 `check_out` write-only-real off | killed (`test_dry_run_never_under_runs`) | 0 | unchanged |

- **Repo state afterwards:**
  - the repo script is still at `2dd18694` (and the scratch copy is restored);
  - the real `comparators_L` tree matches its pre-run snapshot;
  - the real registry holds no row from these runs. Its only 2 `orbit_round3/m2l_comparators` rows, `930b446fd0e8` and `d3976c9d1dad`, are the O44 registration at 20:41 EST, before these runs. The audit hook refused no write in any of them.
- **M2's mutants.** M2 reports the same five mutants killed in its own scratch tree, and I reproduced them independently: expect_dry_run_off, dry_passed_off, write_out_only_off, dryrun_scratch_off and code_pin_off.

**Earlier finding: closed.** `test_write_needs_passed_dry_run` no longer depends on the guards. With any of C1–C3, the test fails, and any write it could reach lands in tmp.

**Notes (not blocking).**
- **N-1: the docstring promises a registry check the code does not make.** `_isolate`'s docstring says "the real bundle directory and the registry must be unchanged". The code checks only the bundle tree. Because the script never writes the registry and `log_result` raises, the claim still holds in effect, but the docstring promises an explicit check the code does not make.
- **N-2: one test needs the `sentinel2` env.** Two tests need `lightgbm`: `test_gbm_load_refuses_tree_count_mismatch` and `test_o44_deterministic_bag_reproduces_itself`. Under an env without it they fail on import. This is an environment note, not an isolation one.
