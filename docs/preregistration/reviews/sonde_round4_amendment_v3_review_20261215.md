# Independent review: M1 SENTINEL-Sonde, round-4 amendment revision 3

**Window:** opened 09:36:34 EST, hashes recomputed 09:44:15 EST immediately before this verdict, 2026-12-15, both from `date` on the host. **Nothing moved in the window**: no file under `docs/preregistration` has an mtime inside it.

**Reviewer:** the independent reviewer of the M5 bioassess round-3 entries. I wrote none of this amendment, its diff, its pins or the earlier confirmation.

**Read-only.** Only this file was written. Checks ran against the repository read-only or in scratch copies.

## Bytes

| File | sha256 | mode | mtime |
|---|---|---|---|
| `docs/preregistration/sonde_round4_amendment.md` | `2909c1d27d938b4729a0cf4af78f8bfc4c95078d4e2f295aa757b8748e8ca606` | 0664 | 09:02:07 |
| `docs/preregistration/sonde_round4_code_pins_v3.json` | `7367a74a606f0b466201542ac9b137e29403560a717dafb3dd1ed1c2de856696` | 0444 | 09:35:03 |
| `docs/preregistration/sonde_round4_amendment_v2_to_v3.diff` | `159085abf16a9248f2dec644474638ab6cd8ca8e2bb9a5db6182674d55f451f2` | 0664 | 09:35:03 |

Identical at window open and at the recompute. The 0664 mode on the amendment is the lead's deliberate pre-stamp state and is not treated as a defect.

## Verdict: **PASS. Nothing blocks the stamp.**

One MEDIUM finding (a budget contingency), four LOW, one correction to my own method. Severities below.

## 1. The diff is the change — PASS

**The v2 base was established from disk, not from any message.** Four bioassess staging trees (`a21a`, `a22`, `a23`, `a24`) each carry a copy of the amendment at `1211cbcc3efcdeeda0c750ba5ddea3b0bf63a1bc8243d3582a754309253a6298` with the preserved source mtime 2026-12-14 21:06:47, i.e. the file as it stood before today's 09:02:07 edit. Four independent copies, one value.

Applying the diff to that base with `patch` yields `2909c1d27d938b4729a0cf4af78f8bfc4c95078d4e2f295aa757b8748e8ca606` and `cmp` reports it byte-identical to the amendment on disk. **Because the reconstruction is exact, the diff accounts for every difference**: nothing in v3 is absent from it.

The byte-prefix method does **not** apply here and I did not use it: this is not an append but 13 interleaved hunks, 87 added and 21 removed lines. Exact reconstruction is the available proof, and a line count would prove nothing.

## 2. C1 seeds — PASS, with one clarity finding (LOW)

- **The counts follow from the structure.** The candidate has 3 seeds (R4-B's final refits, and for R4-S the stack with R4-B seed *s* and each learned member's seed *s*); every learned reference has 3 final seeds; deterministic references have one fit. The every-seed rule quantifies over every candidate seed against every reference seed, giving **3 × 3 = 9** pairs for a learned reference and **3 × 1 = 3** for a deterministic one, exactly as stated.
- **LOW — the per-reference mean is not over the same pairing.** It is "the mean over *s* of median_site_skill(c_s, r_s)", i.e. the **diagonal** *s* = *t*, three of the nine pairs. That is a sound statistic and unbiased, seed labels being exchangeable, but it sits immediately after the nine-pair rule, so a reader may take the reported mean as summarising what the gate tested. One clause would fix it: say the mean is over the three matched pairs, not the nine the gate tests.
- **Holm p is the conservative reading, not an understatement.** "The maximum over leads × seed pairs × references" is the intersection–union combination: the global null is rejected only if every component is, so the max-p is the most demanding combination available, and it cannot understate the family. The Holm family stays the ≤ 3 confirmatory variables, with the per-variable IU p feeding it. Consistent with §2.3's "intersection–union p".

## 3. C1 budget — arithmetic PASS; one MEDIUM and one LOW contingency

Recomputed from the tables, not from the totals:

- **Stage 2:** 75 + 90 + 66 + 26 + 4 = **261** ✓
- **Stage 1 points:** 33 + 6 + 11 + 18 + 10 + 24 + 30 + 54 + 4 = **190** ✓
- **Stage 1 lows:** 25 + 4 + 7 + 11 + 6 + 12 + 15 + 40 + 4 = **124** ✓ — the corrected low is right, and the high (50+12+25+35+22+48+90+75+4 = **361**) matches its correction from 360.
- **Total:** 190 + 261 = **451** against 460, leaving **9 GPU-h**.

**MEDIUM — A7's line-level stop sits above the headroom.** The TimesFM-3.0 line's own rule is "stop-and-ask if > 45" against a 30 point estimate. A7 can reach 45 without triggering that stop, which puts the total at **466**, over the cap, while the line guard is satisfied. Only the general rule — report "before any projection passes 460" — catches it. Tying A7's threshold to the remaining headroom rather than to a fixed 45 would close the gap.

**LOW — R4-C cannot fit in 9 GPU-h.** At about 40 GPU-h, approving it after G-0 puts the total at ≈ 491. The text says it is outside both stages and needs a lead OK, but does not say the OK must also settle the cap.

**Observation.** A6's point estimate (24) equals its own flag threshold ("flag at 24"), so that line flags on arrival.

## 4. C2 — PASS; one item carried only in spirit, one wording divergence

**The list has 8 numbered refusals, not nine.** The ninth bullet in the brief appears to be the "counts row holds aggregates only" paragraph that follows them.

Item by item against the confirmation's §3.3:

| # | Spec vs condition |
|---|---|
| 1 | Carried. Allow-list, full-string match, `columns=None` refused, projection checked against the schema before reading. The confirmation's enumeration of `_mean/_min/_max/_median` is subsumed by "any column outside the exact allow-list". |
| 2 | Carried; the rationale (those tiers hold values only) is dropped, the refusal is identical. |
| 3 | Carried in full: `read_table(path, columns=…)` only, no `ParquetFile`, metadata or statistics object returned or logged, nothing beyond column names printed. |
| 4 | Carried: only per-(site, variable) integers or dates, plus the per-variable G; no per-hour return, cache or write. |
| 5 | Carried **with a wording divergence** — see below. |
| 6 | Carried: lead-written authorisation pinning the script's sha, second run refused without re-authorisation, both runs reported. |
| 7 | **Carried only in spirit** — see below. |
| 8 | Carried: content pin verified before and after, per-file just-in-time 0400 → read → 000 in a `finally`, directory 0300, every unlock and relock logged, crash leaves at most one file at 0400 for the next lock check. |

**LOW — item 7 is the one carried only in spirit.** The spec says "a run while any look claim is open" but drops the confirmation's definition of open (`sonde/looks/*/CLAIM.json` without `SCORED.json` or `ABORTED.json`). The guard does not exist yet, so this text is the builder's instruction, and the test for "open" is now undefined in it.

**LOW — item 5's wording differs, and the amendment is the better text.** The confirmation reads "any non-reserved or unknown site", which points the wrong way: the new-site list is the allowed set and reserved sites are what must never be touched. The amendment reads "any site not on the sha-pinned new-site list", which is coherent and matches the mechanism both documents give (paths built from the list, directory never listed). Recorded so the lead knows the two documents differ in words and which one governs.

Two confirmation allowances are dropped in the **stricter** direction, which is not a defect: the aggregate `lock_log` record, and sending per-site detail to the look's exempt directory.

## 5. C3 — PASS

- **The quote is exact.** `timesfm-3.0.2.dist-info/METADATA` lines 93–95 read "…TimesFM 3.0 pretrained weights are distributed under the separate `timesfm-non-commercial-license-v1.0` license and are **restricted to non-commercial, non-production use. Commercial or production use** of the default pretrained weights **is not permitted**." Both quoted spans appear verbatim; the join crosses a source line break and the ellipsis replaces "of the default pretrained weights". The attribution to "the 3.0 pretrained weights" is the source's own subject.
- **Research-only covers the live trial explicitly**: "not deployable (including the live trial)", and the label and every report must say so.
- **The Moirai reason does not rest on nothing.** With the licence removed it rests on the §8.1 table, where Moirai 2.0 has the worst rCRPS of every TSFM listed (0.702, against TimesFM 3.0 + cov 0.640 and Chronos-2 + cov 0.650), and on `uni2ts` not being installed. Two grounds, neither licence-based.

## 6. C4 — PASS, verified independently

- `results/series.csv` and `data/site_table.csv` are **absent**; `deleted_shas.txt` holds four shas, the two C4 ones stamped 2026-12-15T13:54:45Z.
- **The zero is mine, not M1's.** I scanned all 12 remaining files with the project's own `sentinel.data.reserved.is_reserved`: 75 distinct 8–15-digit tokens, **0 reserved-site hits**. A positive control confirms the checker fires on a genuine reserved ID (`010228955` → True), so the zero is not a silent false negative.
- The incident log keeps the reviewer's caveat that "no hourly file read" cannot be proven now the zip is gone. That is the right disclosure and I repeat it rather than resolve it.

## 7. Outcome-informed — PASS, with a qualifier that the amendment itself states

- **Folds 2 and 3:** exactly one registry row mentions them, `398003051097`, `sonde_r3/scale_floor`, metric `n_variables` = 5 — a fit-row/floor count, not an OOF metric. v3's corrected description of that row is accurate.
- **Round-4 GPU hours are 0:** 63 `sonde_r4/*` rows exist, **none** with a GPU metric; the only round-4 experiments are `code_pins` and `diag_fold1`.
- **No look is open:** `sentinel_runs/sonde/looks` does not exist, so no `CLAIM.json` can be open.
- **Qualifier.** 60 `sonde_r4/diag_fold1` rows do exist, carrying `median_site_crps_skill_vs_gbm_Q19` values, all negative (−0.18 to −0.74), written 01:55:51–01:55:55Z — **before both** the v2 pin row (02:09:06Z) and v3 (14:35:03Z). They are therefore not new information in the v2 → v3 delta, and v3 newly requires that fold-1 development scores be registered as development rows, disclosed, and never used as G-0 inputs. No confirmatory outcome exists, so nothing in v3 can be informed by one.

## 8. The pin entry — PASS, and "no code changed" is proven

- v2 and v3 both hold **71** pins with **identical key sets**, and **exactly one** pin hash differs: `docs/preregistration/sonde_round4_amendment.md`, `1211cbcc…` → `2909c1d2…`, the amendment's own self-pin. That is the claim "no code changed between v2 and v3, only spec text", demonstrated rather than asserted.
- All 71 pins verify against disk **using the project's own digest functions** (`sentinel.models.sonde_r4.pins.pin_of`), 0 mismatched, and the project's own `verify_entry()` passes, returning entry sha `7367a74a606f0b46…`, 71 pins and row `9685b79a4b4e`, superseding `e7d33a558c59`.

**A correction to my own method, recorded because it is the same class as the harness fault in my addendum_24 work.** My first pass reported two mismatches, on the `dir` and `dir_npz` pins. They were artefacts of my own directory-digest convention: the project hashes a JSON list of (relative path, file sha256) pairs, and `dir_npz` restricts the walk to `*.npz`. Using the project's function, both match. A reviewer who invents a digest convention measures their own convention.

## Severities and what blocks the stamp

| # | Finding | Severity | Blocks |
|---|---|---|---|
| 3 | A7's stop-and-ask threshold (45) exceeds the 9 GPU-h headroom, so the line guard can be met while the total reaches 466 | **MEDIUM** | no |
| 2 | The per-reference 3-seed mean is over the diagonal, not the nine pairs the gate tests | LOW | no |
| 3 | R4-C's ≈ 40 GPU-h cannot fit the headroom; the lead OK is not tied to a cap decision | LOW | no |
| 4 | Refusal 7 drops the definition of an open look claim | LOW | no |
| 4 | Refusal 5's wording differs from the confirmation's, the amendment being the coherent one | LOW | no |

**Nothing blocks the stamp.** All five are one-clause changes and none alters a gate, a threshold, a family or an estimand. The MEDIUM is the only one I would ask to be closed before Stage 1 spends against A7.

---

On the tree-21 sonde failures I reported in the M5 work: the determination (row `cd20bf7d7291`) is accepted. The eight FAILED lines I printed were **the tail of a truncated list, not a count** — my harness sliced the last eight matching lines and dropped pytest's summary line, so a count could not be read from it at all, and I presented it as though it could. Two rules follow for my own work, and I have applied both here: a reviewer's tree is rebased onto the current pin before any suite runs in it, and a harness that truncates prints the summary line or says the list is truncated.
