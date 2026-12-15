# SENTINEL-Orbit: review of the Test-L §6.4 unit-balanced draw (lead ruling O39)

- **Reviewer:** independent reviewer (AI-assisted).
- **Date:** 2026-12-14, 08:38 EST, from `date`.
- **Rule applied:** `docs/preregistration/orbit_round3_lead_ruling_o39_testL_draw_20261214.md` (`4dbe0aa9…`, stamped in row `19aff17c5c11`, `written_by: lead`): item 3 fixes the procedure and item 5 lists the checks. The rule also rests on round-3 amendment §6.4: at most k = 10 rows per role block, seed 20261207, drawn from the locked ids.

## Under review

| File | sha256 | Tests |
|---|---|---|
| `scripts/data/orbitv3_testL_draw.py` | `be131e96990e4bfb89ab58453fac41ba6d7ae6cf5af622904ef8efcc153c2a73` | `tests/test_orbitv3_testL_draw.py` `b8e07ff0059c7b1cd35430b4b8297c0dd49a64d5c9c2f0b4bb9c808c38a9a43f`: **9 passed** in a scratch tree (empty data root) |

- **Inputs, confirmed:**
  - the id list `d0d6713c…`;
  - the lock record `39428960…`;
  - the AquaCorr table, equal to the lock's `inputs_sha256` (`e73c1707…`);
  - the split `ffe288f2…`.
- **The lock script `orbitv3_testL_lock.py`** (`e6bc74df…`) is imported, not copied. It is unchanged against HEAD (commit `c0606d7`).
- **No draw output exists** under `docs/preregistration/`.

**How I checked.**
- **Reading:** the full code.
- **Dry run:** the script's own dry run once, under an audit hook that refuses every write outside the scratchpad (0 refused).
- **Independent re-implementation** of O39 item 3, written from the ruling text (`atlas/drawcheck.py`, under the same hook). It:
  - reads only `matchup_id`, `site_id`, `lat`, `lon`, `chla_n_same_day` and `sdd_n_same_day`;
  - assigns split-v3 blocks with `split.assign` and the lock's read-only lake lookup;
  - ranks each block's eligible rows by `sha256(f"{id}|{target}|20261207")`, takes the first 10, and writes the CSV text by hand;
  - also runs the script's `draw()` on the keys in a shuffled read order.
- **Mutations:** 10 on a scratch copy.
- **What I did not do:** use `--write` or `--pin`, load any label value column, or edit any file other than this one.

## Verdict: PASS

All four checks of O39 item 5 hold.

1. **Keys only.**
   - The script reads exactly the lock's `KEY_COLS`: ids, site, coordinates, date, sensor, QC, region, source and the four same-day COUNT columns. It refuses any other column.
   - No value column is loaded.
   - The record states `keys_only: true` and `label_values_read: false`.
   - The lake cache is not written: `lakes_readonly` computes in memory, and no write was refused.
2. **Determinism and a byte-identical re-run.**
   - The script's dry run gives CSV `d40a6f80419be57e661e98c55b9586c889c7734743e8c35b8788eac5cb78e03f`, as in M2's two runs.
   - Its `draw()` on a shuffled read order gives the same sha.
   - **My independent implementation gives the same bytes, `d40a6f80…`.**
   - The ranking is a total order within each block, because the hashes come from unique ids. The record contains no timestamp, so it is deterministic too.
3. **Counts agree with the lock.** Both the script's check and my own rebuild give:

   | Cell | Rows | Water bodies | Role blocks |
   |---|---|---|---|
   | any | 37,124 | 1,630 | 277 |
   | chl-a | 12,409 | 1,270 | 245 |
   | Secchi | 28,873 | 1,402 | 229 |

   Every locked id is test-role. `split.assign` is a per-point function (spatial blocks and `role_of_block`), so assigning blocks on the locked sites alone gives each row its lock-time block.
4. **The procedure matches item 3 exactly.**
   - **Per target:** chl-a and Secchi are drawn separately.
   - **Eligibility:** `chla_n_same_day > 0` and `sdd_n_same_day > 0`. These are the presence flags the lock's `counts()` uses.
   - **Role block:** the split-v3 `block`.
   - **Rank:** ascending `sha256(f"{matchup_id}|{target}|20261207")`, and the first min(10, n) rows are taken.
   - **Draw:** chl-a 1,594 rows from 245 blocks (132 blocks with fewer than 10 eligible rows; median 8, max 1,127); Secchi 1,577 rows from 229 blocks (112 below 10; median 10, max 5,756).

**The hash string form.**
- I read "sha256(matchup_id | target | 20261207)" as `f"{matchup_id}|{target}|20261207"`:
  - `matchup_id` is the decimal integer (int64), with no padding;
  - `target` is the lock's count key, `chla` or `secchi`;
  - there are no spaces.
- This is the project's `a|b|seed` form. `devv6a.py` hashes `f"{key}|{s}|{H_SEED}"` and `f"{waterbody}|{date}|{H_SEED}"`.
- I do not read it any other way. A spaced form, another field order or another target token (`chl-a`, `sdd`) would each give a different draw. Mutants D1 and D2 show the tests pin the chosen form, and the record writes it out, so the reading is fixed and visible.

## Notes

**N-1 (Low; recommended). Three refusals have no test that fails without them.**

| Mutant | Refusal | Note |
|---|---|---|
| D8 | Rebuilt counts must equal the lock's | It passes on the real data, as checked above. |
| D7 | The non-key column guard | It cannot fire while `KEY_COLS` is a constant, so it is a guard against a future edit of the lock script. |
| D9 | A second `--pin` is refused | — |

**Suggestion:** a synthetic test each for D8 and D9.

**N-2 (Information). The lock script's sha is recorded, not checked.** The Test-L lock record holds no code sha, so the draw cannot check the lock script against it. The draw records `lock_script_sha256` (`e6bc74df…`), and that file equals its HEAD commit.

**N-3 (Information). Partial write.** `--write` writes the CSV, then the record. If the record write failed, the CSV would remain and a re-run would refuse. This is harmless, and it would be visible.

## Mutations (10)

| Result | Mutants |
|---|---|
| **Killed (7)** | D1 (spaces in the hash string), D2 (field order), D3 (k = 11), D4 (rank by id), D5 (eligibility ≥ 0), D6 (id-list sha unchecked), D10 (seed changed) |
| **Survived (3)** | D7, D8, D9 (N-1) |

## Where the evidence is

All under the scratchpad `atlas/`: `drawcheck.py`, `drawcheck.out` and `mutate_m2s.py`.
