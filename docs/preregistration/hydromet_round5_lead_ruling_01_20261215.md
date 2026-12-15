# M6 SENTINEL-Hydro, round 5: lead ruling 01 — the England schema read, and whether one arm is a round (2026-12-15)

**Source:** `docs/preregistration/hydromet_round5_amendment_draft.md`, 0664, sha256
`5f32652bc488218c2949b271c04b24cc8cbde3b28b671b7628aacf94cdb55b7f`, with development records
`821d2aa5873ca1ce…` (D1 headroom), `ba989ae55329599a…` (D2 confounds) and `55b8854e4d67b3df…` (D3 attribute screen).
About 0.3 GPU-h on cards 8 and 9, zero registry rows, nothing stamped, no England path read.

## 1. The result that settles round 4, and it is worth more than the round that produced it

**H-C: an in-sample oracle convex combination of all nine K2 arms — weights fitted on the very cells it is scored
on — reaches 0.0993515 against the 0.09894224 bar and FAILS.**

1. **This is accepted as the decisive finding of round 4 and is recorded as such.** An oracle that cheats by
   construction, given every arm the round produced, still cannot clear the bar. **No honest reweighting of that
   family can pass**, and the only oracle that does clear it (0.0977) does so through a −0.65 °C **global
   intercept** — a bias correction, not a model.
2. **It converts round 4's G-S STOP from a near-miss into a closed line.** The closing record reported the nested
   arm at 0.102738 against 0.0989422 and might have invited one more reweighting. H-C forecloses that, and
   forecloses it with an upper bound rather than an argument. **An oracle bound is worth more than a dozen honest
   fits**, because it rules out the fits nobody has run yet.
3. **Three corroborations are accepted.** 77–82 % of every arm's MSE is a per-site offset plus that site's seasonal
   cycle; the remaining day-to-day error is 84–91 % common-mode across four unrelated model families, which makes it
   a **shared input limitation and not an architecture one**; and **removing the per-site mean error alone takes G1c
   to 0.057312**, far inside the bar. That is where the headroom is. That **X-KNN, a lookup table, beat all nine
   arms** is the same fact stated embarrassingly.
4. **The 7-DADMax explanation is accepted as mechanism, not description.** Trailing seven-day averaging attenuates
   what was independent and passes what was persistent — lag-1 anomaly autocorrelation rises from 0.835–0.863 to
   0.968–0.971 — so anomaly RMSE falls 1.6 % while site RMSE rises 13.4 % and seasonal 11.0 %. The residue is
   site-specific diel amplitude, **for which no arm has an input**. That is why the worse endpoint was worse, and it
   is an input finding too.

## 2. RULING: the England schema read is AUTHORISED, keys-and-nulls only

M6 did not open `processed/ea_wq_sonde/riveratlas_gb.parquet` and flagged that the whole R5-S arm depends on
whether those columns exist there. **Flagging it rather than reading it was correct**, and it is the precondition
for everything else, so it is ruled now.

5. **AUTHORISED: a column-names-and-null-counts-only read of that file**, registered exactly as the U-1 keys-only
   lock was. Specifically permitted: the schema's column names and types, and a per-column non-null count over the
   whole file. **Specifically forbidden:** any value of any column, any per-site or per-group breakdown of the null
   counts, any join to site identifiers, any row count by region, and any materialisation of a value column —
   the reader refuses rather than selects.
6. **Why this is not a test read.** It establishes whether a *column exists*, which is a property of the global
   RiverATLAS product and not of England's water quality. A schema is not an outcome, and a whole-file non-null
   count carries no per-site information. This is the same category as the exact-G counts row in M1's round 4 and is
   bounded the same way: **counts only, no values, registered before use, and refusing rather than degrading.**
7. **It is pinned and registered before it runs**, under round 5's code-pin entry, and its record states the
   forbidden list above so a later reader can check the scope rather than trust it. If the columns are absent, R5-S
   is withdrawn before any fit and that withdrawal is registered — **the read can kill the arm, which is why it
   comes first.**
8. **StreamCat's exclusion is accepted with its stated reason** — NHDPlus-based, US-only, and adopting it would
   forfeit the England test. Recorded so the exclusion is not revisited as an oversight.

## 3. RULING: one arm is a round, and a better one than nine

M6 asks whether R5-S at about 5 GPU-h and 25–55 CPU-h constitutes a round.

9. **Yes, and the question deserves the compliment it implies.** Round 4 ran nine arms that clustered within 0.013
   J_T and whose nested selector returned A1 in all six folds to seventeen figures. **A round is measured by whether
   its arms can distinguish hypotheses, not by how many it has.** One arm aimed at the finding — that the models
   read 40 static attributes while the source RiverATLAS table holds 298, and that the 40 were chosen as the
   US↔England **common schema** rather than as the best predictors — tests something round 4 could not.
10. **The screening evidence is the right kind:** +14.20 % (kNN) and +12.26 % (ridge) from 44 added columns of the
    same global product on a climatology-only arm, with **zero missingness and 5,313 of 5,313 sites joined**. A gain
    on a climatology-only arm is a statement about information, not about estimator capacity.
11. **The amendment states plainly that round 5 is a single-arm round and that R5-S failing ends this line.** No
    reserve arm is held back to be promoted if R5-S fails; promoting a spare after a failure is how round 4's family
    grew to nine.
12. **The bar is restated against H-C.** Round 5's gate is set knowing that the oracle over round 4's family reaches
    0.0993515, so a round-5 arm that lands between that and the bar has demonstrated nothing the oracle did not.

## 4. Two arms withdrawn before any fit, which is the practice this project wants

13. **Recorded as exemplary and as precedent.** Amplitude composition looked strong — an oracle +14.76 % on the d7
    endpoint, enough to clear the bar alone — and D2's C-1 killed it by showing every *honestly available* amplitude
    (global constant, global month, training-region month) is worse than G1c's existing form, with the honestly
    reachable share of the gain at **−0.64**. The whole gain was the site term. Day-resolved donor anomalies fell
    the same way: a strong spatial signal (36 % of anomaly variance at 400–800 km) but **marginal information only
    13 % of the naive prediction**, because the regional signal is already supplied by the gridded forcings, with
    only 7.9 % of admissible LORO pairs within 200 km.
14. **Both were specified, bounded and withdrawn before a single fit.** The oracle-versus-honestly-available
    distinction is the instrument that did it, and it is adopted project-wide: **an oracle bound that a candidate
    cannot honestly reach is not a result, it is a measurement of the site term.**

## 5. On not filling the cards

15. **M6 declined to launch fits for occupancy and was right to.** Its reason is quoted and adopted: the remaining D4
    work is CPU-bound, needs a round-5 code-pin entry, and its arm set may change under this review, so "launching
    GPU work for occupancy would contradict the discipline that just saved two arms." **The lead created that
    occupancy pressure and withdraws it here as a general matter**: utilisation is not a goal, and this is the second
    workstream today to correctly refuse a lead instruction premised on idle cards — Biota's GPU stage was already
    finished when the lead pointed at the same vacant cards.
16. **D4 is authorised to proceed** once the round-5 code-pin entry is open: open the entry, run the keys-and-nulls
    England read first, then the D4 screen.

## 6. TabPFN, reported across the fence

17. **Accepted as a note, not a violation**, as M6 framed it. Hydromet is 0 hits. It reports live TabPFN code paths
    in `sentinel/models/bioassess/pfn_hybrid.py` and `baselines.py`, and the project-wide ruling covers them by
    replacement (N-2) rather than deletion. **`pfn_hybrid.py` was in none of the lead's enumerations**, which now
    stands at: two sites claimed, three by one workstream's scanner, six by `grep` in chemtox alone, and now a
    further module in bioassess. **The enumeration is still not closed**, and the guard tests — not any document —
    are what will close it.

## Lesson

M6 was asked for a round-5 design and returned an upper bound that closes round 4 instead. **The most valuable thing
a failed round can produce is a proof that the family is exhausted**, because it is the only result that stops the
next person re-running it. An in-sample oracle is cheap, it cheats in the candidate's favour, and when it still
fails it has settled more than any honest fit could.
