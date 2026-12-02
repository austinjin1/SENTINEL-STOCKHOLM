# SENTINEL-Orbit — lead rulings 03: the pre-test review's six items, and the ruling of record for the selection switch

Written by the campaign lead, 2026-11-13 23:55 EST (time from `date` in the same command). These are rulings
**R-01 to R-06** from the independent pre-test review of the regenerated dev_v5 freeze candidate (sha256
`de0bc2c7fe62a4892e974a1953e06f4beef0c146dfdd76edd4387e95fe165fe4`), whose verdict was **`fix_then_rereview`** on
one blocking finding ruled separately. **This file is also, by §1 below, the dated ruling of record that R-01 asks
for.** It authorises no look, no freeze and no fit.


## 1. R-01 — the citation defect, and the ruling of record it was missing

**The defect, verified by the lead rather than accepted.** Rows `cd8afa764afb` (the selection switch) and
`fb7474432753` (its cost) both name `docs/preregistration/orbit_arch_v2_gate_lead_rulings.md` as their
`authority.rulings_file`, at sha256 `05c76481f715e670…`, and the lead confirmed that hash. **But that file
contains no ruling on the switch or on its cost** — searched case-insensitively, it contains the word "switch"
**zero** times and "cost" **zero** times. The ruling text exists only inside the rows that cite it, and the
reasoning lived in `LEAD_DECISIONS_20261110.md`, which is mode 664 and was edited the same day. **A row citing an
authority that does not contain the ruling is a broken chain of record**, and it is mine: the rows were written by
the M2 engineer carrying my ruling, and I did not check the citation.


**I am not declaring the living document to be the authority.** This afternoon I held SENTINEL-Lite's round 3 at
the gate because a code record had silently lost its link to its predecessor, on the ground that the provenance
chain is what lets a reader reconstruct which decision produced which number **without trusting the workstream or
the lead**. The same standard applies to me. A selection switch that changed which configuration we carry forward
does not rest on a file anyone can edit.


**So, the ruling of record, dated and immutable in this file:**


**(i) The §6 selection rule is applied as written.** It contains **no minimum-margin clause**, so it selects
`satwq_v5_noaug_ssl3` at val chl-a MdSA **48.53253** over the incumbent `satwq_v5_noaug` at **48.56477** — a
margin of **0.03225 MdSA points**, 0.07 % relative, over 97 configurations scored on validation. Row
`cd8afa764afb` supersedes `6e7d3d36dcd6`. My ruling of 2026-11-12 was and is: *lead, 2026-11-12: apply the rule;
the §6 rule contains no minimum-margin clause*. **The rule is not bent to avoid an uncomfortable margin, and it is
not bent to produce one.**


**(ii) The margin is reported with everything that qualifies it, always.** It is 0.032 points against a **per-seed
spread of 5.7 points**; the winner holds both the best and the second-worst single seed; and **neither
configuration clears §15.1** — ssl3 against MDN_B is -3.957 [-8.944, 0.942], p = 0.115, `all_seeds_better` False,
against the incumbent's -3.925 [-9.075, 0.803], p = 0.115. The switch therefore changes which configuration is
selected **and changes nothing about whether we have a claim.** We do not.


**(iii) The cost stands stated, not buried.** My ruling of 2026-11-13 was: *lead, 2026-11-13: the switch stands
and it stands with its cost stated*. The cost is row `fb7474432753`: *The switch to satwq_v5_noaug_ssl3 buys 0.032
MdSA points that no interval can distinguish from zero and costs the only event-level separation from MDN_B we
had: E4a t12 delta Brier (derived - MDN_B P) was -0.0117 [-0.0197, -0.0027], excluding zero, under the incumbent
satwq_v5_noaug, and is -0.0094 [-0.0216, +0.0008], including zero, under the new selection.*


**And the qualification travels with it, neither sentence without the other:** *In the same breath: the derived
route remains indistinguishable from predicting the event directly under both configurations (delta AUPRC vs the
direct head +0.0073 [-0.0097, +0.0183] before, +0.0053 [-0.0052, +0.0122] after), so the separation lost was on a
route never shown to beat its own ablation. Neither sentence is to be reported without the other.*


**Required: an appended row re-citing both `cd8afa764afb` and `fb7474432753` to this file.** The registry is
append-only, so those rows are not edited; the correction row names them, names this file and its sha256, and
states that the authority citation — not any number — is what is corrected.


## 2. R-02 — bind the selection to the candidate. Ruled: yes

No registry row binds `cd8afa764afb` to candidate `de0bc2c7fe62a489…`: the row predates the regenerated candidate
and carries no `candidate_sha256`, **although its own superseded predecessor `6e7d3d36dcd6` does** — the field was
dropped, not absent by design. The arm `base` block has no such field either, though R-19 requires it in every run
configuration. **Add `candidate_sha256` to the arm base block before it is filled**, and have the FREEZE step
record the triple row ↔ candidate sha ↔ FREEZE sha. A selection that is not bound to the artefact it selected is a
selection no one can check.


## 3. R-03 — bind the R-19 gate in code. Ruled: yes

`resolve_config` accepts `fit_scheme='garbage'` and **any** string as a selection row id, never consulting the
registry; the comparator check validates the workstream only, not the experiment, the supersession state or the
scheme. The structural half does work — `select` and `finalize` are refused while the arm files name no scheme,
which is what has kept Orbit from producing an arm number — but once the base blocks are filled, nothing checks
that they were filled correctly. **A gate that accepts `garbage` is not a gate.** Validate the scheme against its
allowed set; require that the named selection row exists, sits in the expected experiment, is **not superseded**,
and agrees on `fit_scheme`; and require the candidate sha. These files are outside the frozen globs, so this costs
no regeneration — there is no reason not to.


## 4. R-04 — a hash written and never read. Ruled: verify it, and lock the file

`track_u.track_file_sha256` is written into the freeze and **read by no code**, while Track-E thresholds are read
at scoring time from `orbit_track_u.json` at mode **664** — a mutable input to an irreversible look. Both halves
close: **verify the key in `load_freeze`** (folded into the regeneration the blocking finding already forces)
**and `chmod 444` the track file**, with its hash recorded in the FREEZE row. A hash that nothing checks is
decoration, and a 664 threshold file is the kind of thing that moves without anyone deciding to move it.


## 5. R-05 — the freeze's own integrity checks are untested. Ruled: add the tests

Surviving mutants show that the later checks of `load_freeze` — split hash, manifest hash, `verify_manifest`,
scoring-code hash, missing keys — along with `verify_weights` and the registry-row closure of open claims, **are
reached by no test**: every existing test fails at an earlier check and never gets there. The reviewer verified by
probe that the code is correct; the point is that nothing would notice if it stopped being. This is the governing
defect class — *a code path exercised only where it cannot fail is not tested* — applied to the very checks that
protect the freeze. Tests are outside the frozen globs, so add them before the look; no regeneration needed.


## 6. R-06 — an empty cell must not vanish. Ruled: register it

`predict_cells` drops an empty cell **silently**: it is absent from `cells.json` and nothing records that it was
empty — and the reviewer notes this is plausible for `testB_2026`. **Ruled: an empty cell is a declared skip
recorded in the output, never an absence.** Register a `cell empty` row. This is the same ruling, for the same
reason, as the one I wrote for AEGIS-TroutRefuge after an empty evaluation frame spent an authorised look: *an
empty set must produce a declared skip, not silence and not a zero.* Fold the fix into the regeneration.


## 7. What these rulings do not do

They authorise no test look, no FREEZE file, no fit and no claim; they change no threshold, metric or comparator;
and they do not disturb the blocking finding's own ruling, which stands and which the re-review must clear first.
§15.1 remains unmet by either configuration, and nothing here moves Orbit closer to a claim — it moves the record
closer to being checkable, which is a different and prior thing.

