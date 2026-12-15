# M2 SENTINEL-Orbit, round 3: lead ruling O39, the timing and form of the Test-L §6.4 unit-balanced draw (2026-12-14)

**The finding (M2, 2026-12-14).** Amendment §6.4 says the unit-balanced draw "is executed and frozen with its sha256 **before any fit**, keys only". No draw file, script or registry row exists. Atlas and the comparators were fitted on 2026-12-08 and 2026-12-09, so the stated timing was **not met**. This is a deviation and is disclosed with every Test-L result.

**Why the late draw cannot inform the result.**
- The draw is a seeded function of the locked ids (`orbit_testL_ids_20261207.txt`, `d0d6713c…`) and keys only. It reads no label value and no prediction.
- No fit has read a Test-L row: the ids were locked on 2026-12-07 and excluded from training and validation.
- The procedure below is fixed now, before the draw is executed and before any Test-L number exists.

## The ruling

1. **Execute the draw now**, before the D3 fits and before any Test-L number. It is not reused on validation (O25 / O26).
2. **Role block** = the split-v3 role-block id, as the Test-L lock record defines it (`n_role_blocks` in `orbit_testL_lock_20261207.json`).
3. **The procedure is fixed now:**
   - It runs separately per claim target (chl-a, Secchi).
   - The rows eligible for a target are the locked ids that carry that target's measurement. That is a key-level presence flag, the same one the lock's per-target counts use, and no label value is read.
   - Within each role block, eligible rows are ranked by ascending `sha256(matchup_id | target | 20261207)`. The first min(10, n) are taken.
   - The ranking does not depend on the order in which rows are read. It follows the same convention as the lock's §6 fill rule.
4. **Output:** a keys-only file listing target, role block and matchup_id. The script also writes a summary of the per-block row distribution.
   - Both are 0444. Their sha256 is registered in a pin row before any D3 fit.
   - The record carries `label_values_read: false`.
5. **Review:** the draw script and its tests get an independent review before execution. The review checks: keys only, determinism, a re-run that is byte-identical, and counts that agree with the lock.
6. **Disclosure** beside every Test-L result: "the §6.4 draw was executed on 2026-12-14, after the Atlas and comparator fits and before any Test-L number, keys only, by the procedure fixed in O39."
