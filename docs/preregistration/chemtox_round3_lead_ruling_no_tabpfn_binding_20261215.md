# M4 SENTINEL-Toxin: the no-TabPFN ruling binds M4 (2026-12-15)

**This closes a governance hole the lead left open**, found and reported by the M4 workstream on restart.
`docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208.md` (0444) disposes of M4 at line 37 with "**M4:** paused; not
applicable." M4 was unpaused on 2026-12-15 at the project owner's instruction. **The disposition expired with the
pause, and no chemtox document records the ruling at all.** Until this file, a restarted M4 was governed by a stamped
authorisation pointing the opposite way.

## 1. The conflict, verified from the files

| Document | Mode | What it says |
|---|---|---|
| `LEAD_RULING_NO_TABPFN_20261208.md:37` | 0444 | "**M4:** paused; not applicable." |
| `LEAD_RULINGS_ROUND3_20261207_part2.md:16` | 0444 | "TabPFN-2.5 and 3.5 weights (non-commercial licences) are used as **comparators only**." |
| `LEAD_RULINGS_ROUND3_20261207_part2.md:19` | 0444 | "TabPFN **v2** may stay an ensemble member only if the licence on its weights is verified as permissive and recorded" |
| `LEAD_RULINGS_ROUND3_20261207_part2.md:228` | 0444 | "TabPFN follows C2: v2 is an ensemble member only if its licence is verified as permissive. BioPFN is dropped." |

Part 2 §C2 is stamped and 0444, so it is **not edited**. It is **overridden**, here, on the record.

## Ruling

1. **The no-TabPFN ruling binds M4 in full, from now on.** TabPFN in every version and variant is prohibited in
   SENTINEL-Toxin: not as an arm, not as an ensemble member, not as a comparator, **and not as a yardstick**. The
   project owner's instruction is that we build our own novel models, and a prohibition that exempts the yardstick
   exempts the thing a yardstick is for.
2. **Part 2 §C2 is superseded in its entirety as it applies to TabPFN.** The licence condition at line 19 is moot: a
   permissive licence would no longer admit the model. "Comparators only" at line 16 is no longer a permission.
   §C2's disposition of BioPFN (dropped) is unaffected and stands.
3. **The omission is recorded as the lead's.** Re-issue 01's N-4 consequence list omits M4; the 12-08 ruling wrote M4
   off as "not applicable" on a pause that the lead itself later lifted; and no chemtox document carried the
   prohibition. A ruling filed where the governed workstream does not look is not a ruling. **A pause is not a
   disposition** — when a workstream is paused, its rulings are recorded against its restart, not waived.

## 2. Live code: prohibited and reachable, which is a defect even with no caller

Verified by the lead from the files:

- `sentinel/models/chemtox/tabpfn_model.py` — present, **0444**, 6,692 bytes, dated 2026-10-22.
- `sentinel/models/chemtox/spaces.py:52` defines `TABPFN_SPACE`, and **line 84 registers it**:
  `SPACES = {"chemprop": …, "tabpfn": TABPFN_SPACE, "embeddings": …}`.
- `sentinel/models/chemtox/cycle.py:159` defines `CHEMELEON_TABPFN_SPACE`, and **line 183 registers it** as
  `"chemeleon_tabpfn"`.

4. **Round 3 itself is clean and the running fits cannot reach it.** The workstream reported, and the lead accepts,
   that there are zero TabPFN references across the nine round-3 modules and three runners; TabPFN is not in the
   `ARM_LIST` (`A0`–`A4` plus `trident2_reimpl`); it is in none of pin 07's 55 files; and it is absent from the
   amendment §3 ladder. **No stop-work is ordered** and the T7x/T8x sweep continues.
5. **But a registered name is a reachable route, and the route is closed by a guard, not by the absence of a
   caller.** This is the F4 lesson inverted: F4 was a parity gate with zero production callers that three addenda
   called "done", and it was worthless precisely because nothing invoked it. A *prohibited* model entry with no
   caller is the mirror image — harmless today, one dictionary lookup from live tomorrow. **A test asserts that
   `"tabpfn"` and `"chemeleon_tabpfn"` are absent from every space registry M4 loads, and that no module M4 imports
   resolves `tabpfn_model`.** That test is the enforcement; this document is not.
6. **The module is not deleted and the registries are not edited tonight.** `spaces.py` and `cycle.py` are reached by
   the ADORE and prospective code paths of spent rounds, and fits are live under pin 07. The removal goes through its
   own addendum, test and review, with the guard test written first. **Nothing under a pin covering a live run is
   touched** — the incident M4 has already logged twice this round.

## 3. The 73 historical rows, 49 of them on test splits

The lead counted these independently, from `results/registry.jsonl`, rather than taking the figure:

| | count |
|---|---|
| Toxin rows whose `model` names TabPFN | **73** |
| of those, on a split containing `/test` | **49** |
| on a split containing `/cv` | 24 |
| neither | 0 |

By experiment: 36 `adore_chemtox_test`, 9 `chemtox_prospective_test`, 8 each of `adore_chemtox_cv`,
`adore_chemtox_search` and `adore_chemtox_cycle2`, 4 `chemtox_prospective_test_posthoc`. By model: 52 `tabpfn`, 21
`chemeleon_tabpfn`. (Total Toxin rows read as 2,791 at 21:1x UTC; the workstream reported 2,721 earlier the same
evening. **Both are right** — the live T7x/T8x sweep is appending rows as this is written, so the denominator moves.
A count of a growing table carries its timestamp or it carries nothing.)

7. **Those rows stay.** The registry is append-only and those ADORE and prospective looks are **spent**. Deleting or
   rewriting them would be a far worse act than the one being corrected, and single-look discipline cuts both ways:
   a look that has been taken stays taken, including when its contents are now unwelcome.
8. **They are disclosed, and they may not be cited.** No TabPFN row may be used as a comparator, a baseline, a
   reference point or supporting evidence for any present or future SENTINEL claim, label or report. Any report that
   quotes those rounds states that TabPFN appears among their models and that it is prohibited going forward.
9. **No current claim rests on them.** The lead verified that there is no open claim or seal for chemtox, no chemtox
   FREEZE file, and no T7x/T8x row on any split outside `pool_val`. The prohibited rows sit entirely in spent rounds
   and touch nothing live.

## Lesson

The lead disposed of a workstream with "not applicable" because it was paused, then unpaused it a week later without
revisiting the disposition — and filed the ruling in `docs/plans/round3/` where M4's own documents do not point. The
workstream found this on its first hour back and reported it unprompted, including the 49 test-split rows that
reflect badly on its own history. **Report the thing that counts against you; that is what makes the rest of the
report worth reading.**
