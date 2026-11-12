# SENTINEL-Sonde (M1) — addendum 01 to the F-03 lead rulings: ruling F-4

Written by the campaign lead, 2026-11-12 05:40 EST (time from `date` in the same command). This file is an
**addendum** to `docs/preregistration/sonde_arch_v2_f03_lead_rulings.md` (sha256
`e240cf726c239ac7845775ae855a948475f9a83399ec0fd3469e721e846c4ce2`, 0444), which is not edited. The lead requires
every workstream to treat a pinned file as append-only and is not exempting itself from that in order to tidy a
ruling it has already issued. Ruling F-4 was found after F-1 to F-3 were written, and the sequence is part of the
record.


## F-4 — the §0 second table is stale on `sentinel/core/gpu.py`, and the cause is the lead

**The finding.** §0 of the package carries a second table headed *files this round executes but does not edit, and
that the runtime guard does not check*, whose stated purpose is that "an edit to one of them would change a model
or a row set without changing any hash the guard verifies". The lead checked all 15 of those files against disk
before writing the stamp row. Fourteen match. One does not:


| file | §0 second table | on disk |
|---|---|---|
| `sentinel/core/gpu.py` | `a2c79b40f3a7a7d32f761a3a09bc6831a9eab00324b75201f006aa0abf9ee77d` | `2a10c92c2c19f720849b022f9a86cfb897f73e98dddfbf24a301ee12d84fa1de` |

**The cause is the lead's own change.** The lead applied a fail-closed correction to `sentinel/core/gpu.py` at
about 03:35 EST on 2026-11-12 — registry row `3c8ae5f9288b`, experiment `campaign/lead_gpu_helper`, whose
`extra.sha256_before` and `extra.sha256_after` are exactly the two values in the table above, and which records
`written_by: lead`. The M1 narrow re-review was open at the time (08:01:09Z to 08:45:54Z, i.e. 03:01 to 03:45
EST). The reviewer was not told. So the table was accurate when the reviewer checked it and is not accurate now,
through no act of the workstream or the reviewer.


**This is the second instance tonight of one error, and both are the lead's.** Ruling G-03 of the SENTINEL-Orbit
gate rulings records the lead authorising an edit to `looks.py` while an independent review of that file was open.
F-4 records the lead *applying* an edit to a shared module while an independent review that depends on it was
open. The common fault is not the edits, each of which was correct on its merits; it is that the lead changed
files other work was in the middle of verifying and told no one.


**The durable fix, which is a change to the lead's own procedure and not to any workstream's.** Before applying or
authorising a change to any shared module, the lead checks whether that path appears in an open review's file set
or in any workstream's declared dependency table, and if it does, tells the reviewer and the workstream in the
same action that applies the change. A hash table that a reader cannot trust is worse than no hash table, because
it reads as verification.


## What F-4 does and does not mean for M1's results

**No result is affected, and this is checked rather than assumed.** The change to `sentinel/core/gpu.py` alters
only whether a job is handed a GPU: `free_mb()` and `compute_pids()` now return `None` for an unreadable machine
instead of an empty mapping, and `acquire_gpu` refuses the whole pass rather than treating an unreadable machine
as an idle one. It sets no prediction, no score, no row set and no normaliser. The package itself classifies
`sentinel/core/` as outside the scoring-code closure for exactly this reason. And decisively, M1 has fitted
nothing: there are no run directories and no fit rows, so there is no result for a GPU-allocation change to have
touched even in principle.


**The guard is not defeated.** The runtime guard checks the package glob and the three code globs of §6, not the
§0 second table; the review records the second table as a §7 matter the guard does not verify. So F-4 is a
disclosure failure, not a guard failure. That distinction is stated so that neither is mistaken for the other.


## Ruling

(a) The stamp row for this package carries **both** hashes for `sentinel/core/gpu.py`, labelled: the §0 second
table's value and the current disk value, with the id of the change row `3c8ae5f9288b`. The stamp does not assert
that the second table matches disk, because it does not.

(b) The dated follow-up entry that the F-1 ruling already requires also restates the §0 second table with the
corrected hash, names the change row, and says why the value moved. The 0444 package is not edited.

(c) No write-up may present the §0 second table as verified without this addendum beside it.

(d) The lead's procedural change in F-4 applies from now and is to be cited the next time the lead changes a
shared module, so that the rule is visibly in force rather than merely recorded once.

