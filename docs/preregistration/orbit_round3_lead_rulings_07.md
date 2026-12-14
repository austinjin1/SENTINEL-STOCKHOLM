# M2 SENTINEL-Orbit, round 3: lead rulings 07, M2S/test preconditions (2026-12-09)

**When this was decided.** After the arms' validation numbers were registered (v2 selection `156efb5319a9`, A1 kill row `77cd2faf8442`, 05:05–05:06Z), and before:
- any comparator select or finalize row exists;
- any Test-S per-row read;
- any M2S/test candidate exists.

The source is M2's read-only inventory of the stamped preconditions.

## O27. R-14a [REF-ORDER] breach: a deviation, accepted with conditions

**What R-14a requires.** The comparator families "are fitted on dev_v5m and their validation rows registered before, or in the same batch as, the first validation number of the arm they face". Rulings_02 adds: before the first arm number, M2 lists per claim target which families were fitted and which §3.5/§2.5 row each answers, and the lead checks that list.

**What happened.** The arms' validation rows (`orbit_v2_val_dev_v5m`, 05:05Z) were registered first. No comparator validation row exists: `orbit_v2_cmp_dev_v5m` holds cost rows only.

**The ruling.** This is a deviation, accepted because comparator selection is mechanical and favours the comparator: the strongest member is chosen by validation MdSA. Conditions:
1. **The per-target family list comes first.** M2 lists, per claim target, which families were fitted and which §3.5/§2.5 row each answers. The lead checks it against the stamped set before any select or finalize runs. A missing family is a gap to report, never a saving.
2. **The comparator code is frozen as it was.**
   - The independent reviewer confirms from git history and file times that every comparator fit, select and finalize file is byte-identical to its state before 2026-12-09 05:05Z. This covers configurations, member lists, seeds, the R-10 average, the R-11 chains and the R-14b variants.
   - Any change after that time is refused.
3. **The run.** Select and finalize run by that registered code, with no discretion.
4. **Disclosure.** The deviation is stated in the M2S deviation record and in the M2S label text: the arms' validation numbers preceded the comparator validation rows; the comparator selection was mechanical, by code unchanged since before the arm numbers.

## O28. Provenance of `scripts/train/orbitv2_units.py`, and the timing under R-22

**The facts.**
- The A1 kill row and the v2 selection were computed by `orbitv2_units.py` at sha `113e7d1c…`. That file is unchanged in git since `0dfd3d2` (2026-11-12), but the arch-v2 stamp map records `89dce201…`, and the file is in no code pin.
- Both rows were written after both v1 looks were scored.

**What R-22 allows.** The v2 selection and the kill criterion may follow the v1 claims if:
- no look result is used;
- they are applied by registered code with no discretion.

The rows used validation data only, by a mechanical rule.

**The ruling.**
1. **The reviewer resolves the code version.** The independent reviewer recovers `89dce201…` from history if possible, diffs it against `113e7d1c…`, and verifies that the current file implements §3.6, §3.7/R-18a and R-22 as written. (If the stamped version cannot be recovered, the reviewer verifies against the text, as note `64d95f656935` did for `units.py`.)
2. **On PASS,** the lead issues a provenance note and the rows `77cd2faf8442` and `156efb5319a9` stand, with the time order disclosed.
3. **On FAIL,** the kill and the selection are recomputed with the verified code before anything else.

## O29. Lead stamps of the Orbit round-3 code pins (P3-1)

- M2 lists every Orbit round-3 code-pin row with its review file and verdict.
- The lead stamps each pin whose review passed. A pin without a review gets one before its rows count.
- No FREEZE before this is done.

## O30. Answers to F1–F8

| Item | Answer |
|---|---|
| F1 | **R-6 governs.** The lead rulings changed §1.6's reference set to "the widest set, R-6". |
| F2 | At M2S/test:<br>• **O20 extends**: every network is scored for the per-seed rule.<br>• **O16 extends**: events are descriptive, since no per-network calibrated event probabilities are frozen.<br>• **O19 extends**: the water-body sensitivity script is hashed before the claim.<br>• **O21 extends**: tests, runbook and pre-flight.<br>• **O17 and O18 do not extend.** M2S's stamped families apply as written. |
| F3 | The expanded comparator set (E7) was defined for Atlas. With Atlas killed, it is **not** a claim comparator at M2S. It may be reported descriptively only if its members are selected by the stamped rule from already-fitted families with no new fitting. Otherwise it is omitted, with a one-line note. |
| F4 | The "retrospective reconstruction with two-sided image context" sentence applies only to arms with two-sided image context. It is **omitted** for v1 and A0. |
| F7/F8 | **Confirmed.** With A1 failing its kill criterion, Track N is reported with the comparators only and no SENTINEL claim (arch-v2 §2.7). The DOC RF route and R-12 are moot. E9 and O10 apply to dev_v6a, not to the pinned arch-v2 track. |

**Housekeeping.**
- The Test-S key-counts file `d01d20ed…` is set to 0444.
- A Test-S id-list lock, keys only, like Test-L's, is built and pinned before the candidate.
