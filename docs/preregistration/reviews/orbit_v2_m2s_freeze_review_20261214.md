# SENTINEL-Orbit: independent review of the M2S/test freeze package

- **Reviewer:** independent reviewer (AI-assisted).
- **Date:** 2026-12-14, 07:16 EST, from `date`.
- **Basis:** arch-v2 amendment §5 ("the look code gets an independent code review before the lead writes the freeze").
- **Rules applied:** lead rulings R-6, R-17/R-17a, R-18/R-18b, R-20, R-23, R-24, R-25 and C-1; round-3 rulings O19, O20 and O30 F2/F7/F8; the lead rulings of 2026-12-14 as M2 relayed them.

## Under review

All shas were checked on disk at the start and at the end of the review.

| Item | File | sha256 | Tests |
|---|---|---|---|
| A | `docs/preregistration/orbit_S_freeze_candidate.json` (0444) | `564776013e25c26f4b9b980befc89aab64f27621b22f141bf94e33cf7506ea71` | — |
| A | `scripts/adhoc/orbit/orbit_r3_m2s_candidate.py` (outside the closure) | `c9ccc5482e01…` | — |
| B | `scripts/eval/orbitv2_test_s.py` | `8b78522535668fa2753feaf7af9a70aec999308b0b03927209aab27634f657db` | `ef552bba…`: **20 passed** |
| B | `sentinel/models/orbit_v2/lookextra.py` | `7b8da451115e8bf28b04af988fcbb8a8817f9e3f8d954ec405baa8d5ef467f65` | `1bc3a02d…`: **18 passed** |
| D | `scripts/adhoc/orbit/orbit_r3_m2s_preflight.py` | `a49657066d32…` | `b38f5d4f…`: **4 passed** |
| E | `scripts/adhoc/orbit/orbit_m2s_wb_sensitivity.py` | `77a66b16daf7ab7eac6ed1b666b2fd97416c3aa676ec9e34604baff02b3db77c` | `536faf2e…`: **15 passed** |
| E | `scripts/adhoc/orbit/orbit_r3_m2s_wbsens_pin.py` | `9d10fd5839f4…` | — |

**Confirmed unchanged on disk:**
- `looks.py` `bbc1e445…`, `devm.py` `d2b11a5a…`, `m7keys.py` `99c94712…`;
- the lock script `33de275c…`, the lock record `48de012b…`, and the id lists `0ff374d7…` / `d82c47e4…`;
- testrows `30f0685b…` and testcells `2efc82bb…`;
- the split-report script `0466ff04…` and the conformal script `4ea15c10…`;
- the v1 freeze `81ccfa2a…`, the split report `a32520bd…` and the flag file `dc6d87c5…`.

**How I checked.**
- **Reading:** the full candidate, the builder, the look diff against `d45b0e30` / `a21ef094`, the preflight, the O19 script and the pin writer.
- **Tests:** each file run in a fresh scratch tree: empty data root, nice 15, 4 threads, one file at a time.
- **Independent candidate check** (`atlas/fcheck.py`, under an audit hook that refuses every write outside the scratchpad; 0 writes were refused). It:
  - re-derives every listed item from its source files and the registry;
  - writes a *simulated* lead freeze (candidate + the four AUTH keys) to scratch;
  - passes that freeze through the look's own `looks.load_freeze` (with `FREEZE_FILE` pointed at the scratch copy) and then `orbitv2_test_s.check_artifacts`.
- **Data pins:** I re-verified all 14 with `looks.verify_data_pins`, under the audit hook (59 s).
- **O19 dry run:** I ran it on `m2s_dry2_20261214` into scratch at B = 2,000, under the audit hook.
- **Pin writer:** I ran its `--dry-run` in the scratch tree.
- **Environment probe:** I listed the third-party distributions loaded by the look's import path and the comparator bundle.
- **Mutations:** 17 on scratch copies.
- **What I did not do:** read any Test-S row, create a claim marker, write a registry row, write a pin, or use `--write`. I edited no file other than this one.

## Verdict: PASS WITH FIXES

**F-1 must be fixed before the lead writes the freeze.** It needs a candidate rebuild and a short re-check. Everything else checked passes.

## Findings

**F-1 (Medium; required before the freeze). The environment pin is narrower than v1's rule, and the look does not check it.**
- **v1's rule:** v1's freeze records `environment.rule` = "version and RECORD sha256 of every distribution with a module in the look's runtime closure (`orbit_look_closure.runtime_probe`) or `guard.ENV_FLOOR`; verified before the claim" (re-review F-6). It pins 25 distributions, and `orbit_test.py` verifies them before the claim.
- **What the candidate pins:** `guard.environment_pin(ENV_FLOOR)` only. That is 12 distributions, with no `rule` key, and torch's module list is ["torch"] where v1 records ["torch", "torchgen"].
- **What is missing:** my probe of the look's import path (look module + comparator bundle) loads 7 distributions that v1 pins and the candidate does not:
  - `python-dateutil` and `pytz` (pandas date parsing, used for the Test-S dates);
  - `dill`, `six`, `tqdm`, `typing_extensions` and `nvidia-ml-py`.
- **Who checks it:** only the ad hoc preflight calls `guard.verify_environment`. `orbitv2_test_s.py` does not.
- **Fix:**
  1. Rebuild the candidate with the v1 rule: `environment_pin(ENV_FLOOR ∪ the M2S look's runtime-loaded modules)`, with a `rule` text.
  2. Then either:
     - (a) call `G1.verify_environment(freeze)` in the look's step 1, next to `verify_data_pins`. This is a two-line change: a new scoring-code hash and a short re-check; or
     - (b) the lead's go states that a preflight PASS (sha `a4965706…`) immediately before the claim is a condition of the look, and records its output.
  - I prefer (a), for parity with v1.

**F-2 (Low; recommended). Test gaps, by mutation. The code is correct on reading.**

| Mutant | What it removes | Why it is low risk |
|---|---|---|
| G3 | The look calling `LX.under_powered` with `expected_endpoints` | The builder validates the entry against `expected_endpoints(False)`, and the freeze must equal the candidate, so there is no risk at this look. |
| W9 | The O19 script's refusal of a `look_aborted` registry row | Also guarded by the `ABORTED.json` check. |
| W10 | The O19 script's refusal of scoring rows written under another freeze | — |
| P1, P2, P3 | The preflight's R-24 refusal, its O19-pin refusal and its environment check | The preflight tests cover only HEAD, the freeze sha and the disk floor. These three are the gates the lead relies on before the go. |

**Suggestion:** a synthetic test for each preflight refusal.

**I-1 (Information). P-1 of the power-input review is resolved.**
- At 05:56 EST M2 re-ran the conformal dry run under the reviewed code (conformal `4ea15c10`, look `d45b0e30`). It reproduced the prediction table byte for byte (`0d64c73a…`), with the same offsets (`36563d4a…`).
- The evidence is `sentinel_runs/orbit/v2/power_input/val_preds_repro_*_20261214.*`.
- The power input `a948487e…` is the builder's output on that table.
- Suggestion: cite the reproduction in the candidate's `records` when it is rebuilt.

**I-2 (Information). R-24 listing at 07:04 EST.**
- `sentinel_runs/orbit/test_looks/M2S_test` does not exist.
- There are 0 registry rows of `orbit_TEST_S_dev_v5m` or of its `_wbsens` experiment.
- `M2_test` and `M2U_test` both hold `SCORED.json`, so they are finished.
- The lead repeats this listing immediately before authorising (R-24).

**I-3 (Information, for the lead). Every claim endpoint is under-powered.**
- All 16 endpoints of the R-18b entry are flagged under-powered, H1-S chl-a v1 and v2 included: MDE80 exceeds the arm's validation gain against at least one claim comparator.
- The report will say so under R-18b. H1-S stays the one confirmatory family, with 2 hypotheses.

**I-4 (Information). Order of the remaining steps.**
- The preflight requires every listed file to be tracked and equal to HEAD. The candidate, split report, flag file and O19 script are untracked now, so the lead commits them first.
- The O19 pin is written against a candidate sha, so a rebuilt candidate (F-1) needs a pin against the new sha.
- The O19 script and its tests must be 0444 before the pin. They are 0664 now.
- The order is: rebuild the candidate, re-check, set 0444, pin, write the FREEZE, commit, preflight, then the claim.

**I-5 (Information). The dry run's warnings.** The dry-run log shows `RuntimeWarning: invalid value encountered in cast` from `orbit/split.py` (NaN coordinates in the block arithmetic). This is v1 code under the v1 freeze. The dry run's parity and reproduction are unaffected. No action.

## What passes

### A. Candidate

| Check | Result |
|---|---|
| FREEZE_KEYS | All non-AUTH keys present and truthy. The simulated lead freeze passes `looks.load_freeze`: status, candidate sha, split sha, stamped files plus `require_stamp("M2S/test")`, v1 freeze sha and weights, C-1, manifest `e6807cac…` plus `verify_manifest`, and the scoring-code hash `f09d3c98…` (equal to `LK.scoring_code_sha256()` now). |
| v1 | `v1_weights_sha256` is FREEZE_orbit.json's verbatim. `v1_freeze_sha256` is `81ccfa2a…`. The checkpoint list is verbatim. `blend_with` is null. |
| Artifacts | `check_artifacts` passes on the simulated freeze: 5 v1 networks, the 9 v2 networks, comparators `11cd2682…`, conformal `36563d4a…`, and scene flags `dc6d87c5…` (absolute path under `docs/`; 19,975 rows read and validated). |
| Power status | `power_status` equals `status.json`. `status.json` `b6f105f5…` and `power_S.csv` `e63be1e7…` are both listed in stamp row `3d929d5e78e7`. |
| Under-powered | Per (family, target, arm), complete for `expected_endpoints(False)` (H1-S, H2-S, small_lakes × v1/v2; 16 endpoints), with exactly the family's claim comparators. I re-derived every MDE80 and gain (−val_diff) from `power_S.csv` with 0 mismatches, and `LX.under_powered(cand, expected)` passes. |
| Primary cell | `test_s_primary_cell` = `all_rows` = the written split report's (`a32520bd…`, mode `write`) = `status.json`'s. The decision counts and binding counts equal the report's (my I-2 item is closed). |
| Flag sha | `dc6d87c5…` = the report's `scene_flags.sha256` = `weights_sha256.scene_flags`. |
| Data pins | 14 pins with exactly the DATA_PIN_SPECS folders and patterns. The 12 shared ones equal the v1 freeze's content hashes. All 14 re-verify now. |
| SSL and v2 networks | The 9 SSL and 9 v2 network shas re-hash equal. |
| Sealed models | 5 v1 networks, v2, no track_n, the 6 claim comparators and the 4 descriptive models (= `DESCRIPTIVE_MODELS`). |
| Configs | `config_sha256` (a0.yaml) re-hashes equal. |
| Records | Each cited row exists and says what the candidate says: lock 346b4cded788 / aa6e349af192; code-pin stamp e63da0118a7e (stamps b472c113eef3 and conditions the SSL shas on the M2S freeze, which are present); v2 selection 156efb5319a9 (a0, `a1_passed` false); A1 kill 77cd2faf8442 (0.0); K2 1f4fd095dbd3; O34 79969aab6b86; units note a462647d917b. |
| Disclosures | Match the rulings and my earlier reviews; the AquaCorr chl-a rate of 0.075 and Secchi's kNN-set MDE80 of 21.45 match the records. |
| Time ordering | Consistent with the registry: M2/test was claimed 2026-12-08 21:52 UTC; the A0 network folders date from 23:30 UTC; the A0/A1 validation rows and the selection are from 2026-12-09 05:05 UTC. Its statement about later rulings is the lead's to attest. |

### B. Look changes

- **Dry-run flag fix.** A dry run still reads and hash-checks the flag file, then uses the computed flags (G2 killed). The real look's refusal without `artifacts.scene_flags` is unchanged (G1 killed).
- **R-1 completeness.** `under_powered(freeze, expected)` refuses missing or unknown endpoints (G4 killed). `expected_endpoints(has_track_n)` gives exactly the families' arms, and Track N only with a sealed Track N arm.

### C. Dry run `m2s_dry2_20261214`

- SCORED records:
  - primary cell `all_rows`;
  - 1 confirmatory family (H1-S), 2 hypotheses;
  - no label; `assumed` empty;
  - 24 declared skips, all of them `raw` interval cells with n = 0 (12 per cell: the Track N targets × v1/v2 × 2 levels);
  - no non-finite paired difference.
- Parity: v1 15,481 rows, max 1.4e-7; v2 16,071 rows, 3.7e-7; comparators 22,036 rows, 0.0.

### D. Preflight

- It is read-only. Every write would be refused, apart from `git` subprocess calls, which only read.
- It refuses unless HEAD and the FREEZE sha match the go, `load_freeze` and `check_artifacts` pass, everything is tracked and equal to HEAD, and the SSL hashes, data pins, environment, lock code, R-24, the O19 pin and the 60 GB disk floor all hold.

### E. O19 water-body sensitivity

**My dry run** at B = 2,000 reproduced M2's:
- 64 role-block pairs equal the look's `endpoints.csv` within 1e-9;
- 3 declared skips (Track N), 120 planned rows (64 pairs + 32 IUT + 4 label + 4 Holm + 16 O20);
- 0 writes outside the scratch folder.

**The writer's stated readings hold:**
- Holm runs only over confirmatory hypotheses with each family's fixed divisor, as `claims.family` does (W5 killed).
- Track N is declared skips, and a Track N arm or a confirmatory Track N status is refused (W8 killed).
- A pin counts only with the same script sha *and* candidate sha, registered strictly before the single `look_claimed` row (W1, W2 killed).
- A real run ties to the freeze through `TEST_LOOK.json` and the registry rows: the claim row's and seal row's `freeze_sha256` and `sha256sums`, and every scoring row's `config.freeze_sha256` (W10 untested; F-2).

**Further checks:**
- The water-body unit is the look's own `claims.endpoint` with `block` set to the water body and seed 1 (W4, W6 killed).
- Point estimates, row counts and the per-seed rule must be identical between the two units.
- Reproduction against the registered primary rows on a real look (W3, W7 killed).
- E1: `validate` runs before any print or write, then one `n_skipped_cells` row.

**Pin writer `--dry-run`** (scratch tree, script and tests set to 0444 there):
- script `77a66b16…` against candidate `56477601…`;
- code `f09d3c98…` over 93 frozen files;
- no previous pin;
- nothing written.

## Mutations (17)

| Result | Mutants |
|---|---|
| **Killed (11)** | G1, G2, G4, W1–W8 |
| **Survived (6)** | G3, W9, W10, P1, P2, P3 (F-2) |

## Where the evidence is

All under the scratchpad `atlas/`:

| What | Files |
|---|---|
| Candidate check | `fcheck.py`, `fcheck.out` |
| Data pins | `pincheck.py`, `pincheck.log` |
| Environment probe | `envprobe.py` |
| O19 dry run | `o19_dry.log`, `o19out/` |
| Mutations | `mutate_m2s.py`, `lmut7.txt`, `lmut8.txt` |
| Test logs | `r3_*.log` |

---

## Addendum 1 (2026-12-14, 07:47 EST, from `date`): re-check of F-1 and F-2, and review of the FREEZE writer

**Correction to the body.** The R-18b entry holds **16** endpoints, not 14: H1-S 2, H2-S 6 and small_lakes 8. I corrected I-3 and the A table in place. All 16 are under-powered, as the look's own check reports (`under_powered_endpoints: 16`).

**Under review.**

| File | sha256 | Tests |
|---|---|---|
| `scripts/eval/orbitv2_test_s.py` (was `8b785225…`) | `bee08f7ada64f3f15e15ea8f8fb15f52a58b6891ac7ffb3c1c5b15bf7e0d4d81` | `12dba79e…`: **22 passed** |
| Candidate (supersedes `56477601…`; 0444) | `55930518c319cd6b479b8973ef74432e609d921774cd46790ed61328268d0116` | — |
| Builder | `08bed1eb…` | — |
| Pre-flight script (unchanged) | `a4965706…` | `tests/test_orbit_r3_m2s_preflight.py` `2df41cd1…`: **11 passed** |
| O19 script (unchanged) | `77a66b16…` | `tests/test_orbit_m2s_wb_sensitivity.py` `c365a3af…`: **17 passed** |
| `scripts/adhoc/orbit/orbit_r3_write_freeze_s.py` (new) | `2c37048ffc1c444f9f981271f53de9d8e3be9e90f5803200ab6948ff81b051e7` | — |

All tests were run in a fresh scratch tree, one file at a time.

### Verdict: PASS. F-1 and F-2 are closed, and the FREEZE writer passes.

**F-1, closed.**
- **The look:** in the real look's step 1, `G1.verify_environment(freeze)` now runs after `verify_data_pins` and before `prepare` and the claim. The rescore path, which shares that branch, also runs it.
- **R-18b before the claim:** `LX.under_powered(freeze, expected_endpoints(...))` now runs right after `check_artifacts` in both modes, so an incomplete entry is refused before the claim.
- **The candidate's environment:**
  - it carries `rule`, `probe_modules` and 25 distributions;
  - those 25 are identical to the v1 freeze's in name, version, RECORD sha and module list, and include the 7 I named;
  - `G1.verify_environment(candidate)` passes now (25 distributions, Python 3.11.17).
- **The candidate itself:**
  - it differs from `56477601…` only in `created`, `environment`, `records` and `scoring_code_sha256`;
  - `scoring_code_sha256` `2d34f558…` equals the closure hash now;
  - `records` cite the 05:56 reproduction (sha `0d64c73a…`) and this review.
- **My candidate check (`fcheck2`) on `55930518…`:**
  - every item of section A holds again, with 0 mismatches;
  - the simulated lead freeze passes `load_freeze` and `check_artifacts`;
  - 0 writes were refused by the audit hook.

**F-2, closed.**

| Mutant | Killed by |
|---|---|
| P1 | `p1_r24_refuses_a_used_look` |
| P2 | `p2_o19_pin_must_carry_the_current_script_sha` |
| P3 | `p3_environment_change_refuses` |
| W9 | `w9_a_look_aborted_registry_row_alone_refuses_the_run` |
| W10 | `w10_a_scoring_row_written_under_another_freeze_refuses_the_run` |
| E1 (environment check removed) | `real_look_refuses_a_changed_environment_before_the_claim` |
| G3b (pre-claim R-18b check removed) | `real_look_refuses_an_incomplete_r18b_entry_before_the_claim` |

**Caveat on the mutation run:** a time-out stopped the run while G3b was applied, so the harness's restore did not run. I restored the scratch copy by hand to `bee08f7a`, re-ran G3b against its targeted test, and it was killed. The repo file was never touched.

### FREEZE writer: PASS

**Reading.**
- **Preconditions:**
  - the candidate is exactly `55930518…`;
  - the closure hash equals the candidate's;
  - no FREEZE exists;
  - the M2S look has 0 rows in its experiment and in `_wbsens`, and no folder entry (which covers the marker);
  - the O19 script and its tests are 0444;
  - a pin row carries the current O19 sha and `candidate_sha256` = `55930518…`;
  - the review file exists.
- **The body:** the candidate plus the four AUTH keys. Any other differing key is refused. It is written with O_EXCL, mode 0444.
- **Post-write checks:** `load_freeze`, `verify_data_pins`, `verify_environment`, `check_artifacts` and R-18b completeness. Any failure moves the file aside and exits non-zero.
- **The 0444 list:** v2's closure minus v1's, plus the FREEZE, candidate, lock, count and flag files and the ad hoc scripts and tests.
  - The set expression parses as `(A − B) | {…}`, which is correct.

**Exercised in a sandbox:**
- a scratch copy of the tree with its own registry copy;
- a scratch runs root that symlinks every real runs entry except `orbit/round3` and `orbit/test_looks`;
- the real data root, read-only;
- the audit hook, with 0 writes refused.

| Scenario | Result |
|---|---|
| O19 script writable | Refused. |
| No pin row | Refused. |
| Pin naming the superseded candidate `56477601…` | Refused. |
| Correct synthetic pin, `--dry-run` | Prints the would-be FREEZE sha; nothing written. |
| Unintended failure: my tree copy had made the stamped amendment and rulings writable | `load_freeze` refused through `require_stamp`; the FREEZE was moved to `round3/FREEZE_orbit_S.REFUSED_…json`, the script exited 1, and no FREEZE remained. This exercised the rollback. |
| Stamp files back to 0444, full sandbox write | FREEZE written 0444. It differs from the candidate in the four AUTH keys only (status FROZEN). All post-checks passed: `load_freeze` OK, 14 data pins, environment OK, 5 v1 networks, 19,975 flag rows, 16 under-powered endpoints. 55 files were set to 0444 and listed with their shas. |
| Second run | Refused: the FREEZE exists. |

**Notes.**
- `--review` checks only that the file exists, so the lead names the right review file.
- After the write, the 0444 list makes every orbit_v2 code, config and test file read-only. That is intended, since any change would break the closure hash anyway.
- The real repo was not touched: no FREEZE exists, and every sha is unchanged at the end of the review.
