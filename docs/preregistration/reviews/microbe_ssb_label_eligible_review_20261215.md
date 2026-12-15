# M3 SENTINEL-Microbe NEON: review of the fixed-m SSB `label_eligible` recompute (2026-12-15)

The independent reviewer read the code and ran checks only. No repo file was edited except this one. No registry
row was written, no GPU was used, and no test label was read. Experiments ran in a scratch copy, at nice 15 with 4
threads.

**Subject.**
- Lead ruling item 3, `docs/preregistration/microbe_round3_lead_ruling_f1_holm_20261215.md`, stamp
  `190e5cf3ed91`.
- What it requires:
  - `label_eligible` for the strongest-simple-baseline (SSB) family is recomputed from the logged
    `vs_strongest_simple_baseline` p-values;
  - m is fixed at 14 for H-M3 (log_tn is descriptive) and at 8 for H-GEO;
  - a missing or NaN entry counts as not rejected;
  - `prefit_extra.py` is not edited.

## Final verdict: **PASS**

| File | First review (PASS WITH FIXES) | Re-check (PASS) |
|---|---|---|
| `scripts/eval/microbe_ssb_label_eligible.py` | `221001c528268b51cafd1fddc93497c2ace7d8898324d98a69aeb4fbebde42ed` | **`f53caf63cf52dc3084a110523c91ed0341041594b9e9fb3770e6a4a554235292`** |
| `tests/test_microbe_ssb_label_eligible.py` | `eb5f9ebcfb8f4b58bf6069a00317b40d2a6fd360dc0667faea1b1c8f5df6b205` | **`fee91c99f8ceb95ed5e259afb8641651cb0bd9432f898825795bb8f0f7ee4e47`** |

The script is outside both scoring sets. The scoring hashes are unchanged:
- NEON `20343b04c74f…`;
- England `6f2c66da393f…`.

I recomputed both at the re-check.

## 1. First review (script `221001c5…`): PASS WITH FIXES

**(a) Family keys and size: correct.**
- H-M3 has 14 keys: 2 routes × the 7 targets outside `seed_rule.DESCRIPTIVE`, which is `("log_tn",)`.
- H-GEO has 8 keys, the `GEO_TARGETS`.
- The keys come from `families()` and do not depend on which rows exist. Any other size is refused.

**(b) Same rule as the scorer, except for the fixed m: correct.**
- The scorer's rule:
  - H-M3: `label_eligible = passed AND ssb holm_both AND b4.pass` (`microbe_final.py`, the `label_eligible`
    assignment);
  - H-GEO: the same (`geo_look.py`);
  - `ssb_compare`'s `holm_both` means both units rejected and `diff > 0` (`prefit_extra.py:231-233`).
- The script applies the same rule to the logged `passes_all_refs`, `vs_strongest_simple_baseline`
  (`p_site`, `p_domain`, `diff`) and `b4_seeds.pass`, with m fixed. A missing or non-finite p enters at 1.
- Descriptive and missing hypotheses are not eligible.
- **Information.** Suppose the scorer kept a hypothesis but did not log its r2 row (R² not finite, listed on
  `targets_not_logged`). Here it is ineligible, while the scorer's `hm3_label_eligible` list could include it. This
  is conservative and practically impossible.

**(c) Inputs: registry rows only. Correct.**
- The script only imports constants and calls `read_registry`.
- The test that spies on file opens confirms that no data, runs or processed path is opened.
- `TrainingRun` writes only to TRAINING_LOG.

**(d) Refusals: present.**
- Duplicate (split, target) decision rows.
- More than one `freeze_sha256` among the decision rows, including one missing.
- No decision rows at all.
- A second run with the same metric, look and freeze in the destination registry.

**(e) A variable-m implementation would be caught.** `test_missing_hypotheses_keep_m_at_14` drops 2 rows and
uses p = 0.004. At m = 12 that rejects (0.004 ≤ 0.05/12); at m = 14 it does not.

**Runs.**
- The 11 tests passed.
- `--dry-run` on the sandboxes `look_rehearsal/20261215T044112Z/{base, grab_target_under_10, event_without_rows,
  route_time_matched}` gave these results:
  - in every scenario, the recompute equals the scorer;
  - in grab_target_under_10 and event_without_rows, the expected pair of hypotheses is filled;
  - every registry's md5 was unchanged.

### Findings

- **F-a (must fix): `--out-registry` could write a row derived from a sandbox into the real registry.**
  - The command `--registry <sandbox> --out-registry results/registry.jsonl` would log `experiment = "M3/test"`,
    metric `label_eligible_ssb_m_fixed`, split `M3/test/ssb_m_fixed`.
  - That is a test row under `testlook.is_test_row` and not a setup metric.
  - Before the look it would make `TL.claim` and the freeze writer refuse, which blocks the NEON look.
  - The second-run check also read only the destination.
- **F-b (test strength): the sandbox tests could not tell anything apart.**
  - In base, grab_target_under_10 and event_without_rows, every hypothesis had scorer SSB `holm_both` = False. H-M3
    `passes_all_refs` was 0 of 14 and `b4` was 0 throughout.
  - So "base equals the scorer" compared 0 with 0, and an implementation that always returned False would pass.
- **F-c (test strength): no NaN-only shrink test.** `test_nan_p_enters_at_one_and_is_not_rejected` used p = 0.001.
  An implementation that dropped NaN entries but filled missing rows would still have passed.
- **Information:** `--look M3/test_b` refuses with "no decision rows". The scorer logs split `M3/test/<route>` for
  either look, but the script looks for `<look>/<route>`. This should be settled before Test-B.

## 2. Re-check (script `f53caf63…`, tests `fee91c99…`): PASS

- **F-a: closed.**
  - `--out-registry` is removed; argparse now answers "unrecognized arguments", which I checked. The script writes
    only to the registry it read.
  - A non-dry run on the project registry (`src.resolve() == paths.REGISTRY_PATH`) has two further conditions:
    - the decision rows' `freeze_sha256` must equal the sha256 of `docs/preregistration/FREEZE_microbe.json`;
    - `TL.look_dir(look)/SCORED.json` must exist.
  - `test_f_a_…` covers the refusal of `--out-registry`, and the refusal on a stand-in project registry with no
    FREEZE, where no row is written.
- **F-b: closed.**
  - `test_f_b_…` uses a complete 14-hypothesis family with mixed p-values, asserting `0 < rejections < 14`.
  - It includes one negative diff and one failed B4.
  - Each hypothesis is checked against `holm_bonferroni` over the same finite p-values, which is the scorer's own
    `ssb_compare` Holm.
- **F-c: closed.** `test_f_c_…` keeps the rows present, with NaN p for 2 of them and p = 0.004 for the rest, and
  asserts that nothing is rejected.

**Mutation runs (scratch copy).**
- A mutant that drops NaN entries but fills missing rows: `test_f_c` fails.
- A mutant whose `label_eligible` is always False: `test_f_b` fails.
- The unmodified script: 14 of 14 pass.

**Runs.**
- 14 of 14 tests passed in the repo.
- `--dry-run` on the `grab_target_under_10` sandbox left the registry md5 unchanged.

**Remaining, non-blocking.**
- No test covers the case where the FREEZE is present but `SCORED.json` is absent.
- A hard link to the real registry at another path would bypass the `resolve()` comparison. This is exotic.
- The Test-B split naming above is still open.
