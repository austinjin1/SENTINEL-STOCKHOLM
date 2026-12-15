# M1 SENTINEL-Sonde, round 4: C1/C3 re-pin follow-ups — closed out

Written 2026-12-15 by M1 (AI-assisted), staged at 0664. **M1 has stamped nothing.** No pinned or 0444 file was
edited. Verified against disk and the registry, not against the prose of earlier notes.

**Headline: C1 and C3 are both fully met by the stamped revision 4, and NO re-pin is required.** One pin-shaped
residue remains under C3 — the TimesFM-3.0 Hugging Face revision sha — and it is correctly deferred to code entry E2,
which cannot pin it yet because the weights are not downloaded. Details and evidence below.

Method note, at the lead's instruction: every item below is **enumerated and checked individually**. Nothing is
reported by totalling the items expected to pass. That is the same discipline that caught the skipped mutant in the
counts-guard harness — a skipped item reports neither pass nor fail, so only enumeration finds it.

---

## C1 — learned-reference final seeds. **MET. No re-pin.**

The condition required the amendment either to state a named change to round-3 §6, or to book 3 seeds and present the
cap decision; and in either case to say **how reference seeds enter the gate**.

Revision 4 takes the second route, and says how:

- **Seeds are booked at 3**, §9 Stage 2: `B2` "GBM Q19 + LS finals, 3 seeds each (C1)" = **90**, and `B3`
  "Learned-reference finals (LSTM, R-NH, MF, TFT), 3 seeds per configuration (C1)" = **66**.
- **How they enter the gate** is written out in §7, G-1, under "Seeds (C1, lead ruling)": the candidate has 3 seeds;
  every learned reference has 3 final seeds; the **every-seed rule** is the gate — the bound must hold for every
  candidate seed *s* against every reference seed *t*, **9 pairs** for a learned reference and 3 for a deterministic
  one. The per-reference 3-seed mean skill is reported with its CI but is explicitly **the diagonal s = t, three of
  the nine pairs, and is not the gate** (lead ruling M-6). Holm p is the maximum over leads × seed pairs ×
  references. At G-0 every model has one fit per fold, no seeds.

So the reviewer's question — per seed or seed-averaged — is answered as *per seed*, with the seed-averaged figure kept
as a reported diagnostic rather than the bar. That is the stricter of the two readings.

### Budget re-derived from the amendment's own tables, line by line

Not read off the prose totals — parsed from the §9 tables and summed independently:

| | enumerated lines | re-derived | text asserts | match |
|---|---|---|---|---|
| Stage 1 point | 9 (A1–A9) | **190** | ≈ 190 | yes |
| Stage 1 range | 9 | **124–361** | 124–361 | yes |
| Stage 2 point | 5 (B1–B5) | **261** | ≈ 261 | yes |
| **Total point** | 14 | **451** | ≈ 451 | yes |

Stage 1: A1 33, A2 6, A3 11, A4 18, A5 10, A6 24, A7 30, A8 54, A9 4.
Stage 2: B1 75, B2 90, B3 66, B4 26, B5 4.

**Headroom:** 460 − 0.1 spent − 451 planned = **8.9 GPU-h**, which is the "9 of headroom" §9 cites when it rules that
R4-C's ≈ 40 does not fit. Confirmed arithmetically, not taken on trust.

**Why C1 was load-bearing:** at one seed, B2 would be 30 and B3 22, Stage 2 would be **157** and the total **347** —
which sits just under the superseded 350 cap. C1 is precisely what moved the plan from "fits the old cap by 3 GPU-h"
to "needs a cap decision", and the cap was raised to 460. The condition was not cosmetic.

**Cap, for the record.** 460 governs. Amendment line 63 is itself the B7 row — "Budget rebuilt: 460 GPU-h
stop-and-ask (lead, C1), in two stages" — so the stamped amendment restates B7 at 460 rather than merely post-dating
ruling 01's 350. Confirmed by the lead, 2026-12-15. The §9 reporting duties stand at 25/50/75 % of the projection and
before any projection passes 460; A7's stop-and-ask is the lower of its own figure and the remaining headroom (M-1).

---

## C3 — TimesFM-3.0 licence wording and consequence. **MET in text. One pin deferred to E2.**

Three parts were required. All three are in the stamped revision 4:

1. **Quote the non-production restriction.** §8.1 quotes it: the 3.0 pretrained weights are "restricted to
   non-commercial, non-production use. Commercial or production use … is not permitted".
   **Verified verbatim against the installed package**, `timesfm-3.0.2.dist-info/METADATA` lines 88–95: "for the time
   being, TimesFM 3.0 pretrained weights are distributed under the separate `timesfm-non-commercial-license-v1.0`
   license and are restricted to non-commercial, non-production use. Commercial or production use of the default
   pretrained weights is **not permitted**." The amendment's quotation is accurate.
2. **Disclose that any R4-S label is research-only and non-deployable.** §4, R4-S: "**Research-only (C3).**
   TimesFM-3.0 is an R4-S member, and its weights are licensed for non-commercial, non-production use only (§8.1). Any
   R4-S label is therefore research-only, and the model is not deployable (including the live trial). The label and
   every report say so." Repeated at §8.1 consequence.
3. **Remove the licence from the Moirai reason.** Done. §8.1 now reads "**Moirai 2.0:** the weakest TSFM in the table,
   and `uni2ts` is not installed." The CC-BY-NC citation is gone, so the amendment no longer rejects one model for an
   NC licence while accepting another.

### Install and weight state, checked on disk

| Claim in §8.1 | Checked | Result |
|---|---|---|
| `timesfm` 3.0.2 with its `timesfm3` module is in `sentinel2`, no install needed | site-packages | **True** — `timesfm/`, `timesfm3/`, `timesfm-3.0.2.dist-info/` all present |
| Weights `google/timesfm-3.0-pytorch` pinned by HF revision sha at download | HF cache and filesystem | **Not downloaded.** No TimesFM-3.0 weight directory anywhere |
| No code yet depends on an unpinned revision | grep for `timesfm3` / `timesfm-3` / `tf3` across `sentinel/`, `scripts/`, `tests/` | **0 files.** E2 is unwritten, as expected |

### The one open item

**The Hugging Face revision sha for `google/timesfm-3.0-pytorch` is not pinned, because the weights are not
downloaded.** The reviewer flagged exactly this ("The weights are not yet downloaded. E2 must pin the Hugging Face
revision"), and §8.1 already commits to pinning by revision sha at download, after `df` checks.

This is **not** an open re-pin against the amendment. It is a forward obligation on **E2** (§10 step 3: "The
TimesFM-3.0 wrapper (uni and cov, 19-level conversion as for TimesFM-2.5), **with weights pinned**"), which sits
downstream of the counts row and E1 and is itself unstamped. Nothing can or should be pinned for it now. It is
recorded here so it cannot be lost between entries: **E2 may not run TF3 until the revision sha is pinned in a
code-pin entry.**

---

## The other two conditions, enumerated for completeness

**C2 — RQ4-1 counts-only guard. STAGED, under independent review.** Three files at 0664, pin entry v5
(`sonde_round4_code_pins_v5.json`, sha `54ff8e80…23b713`, row `1b8e090db2fb`, 75 pins, supersedes `a8a97fa77505`).
37 of 37 tests pass in the repo tree, 20 of 20 mutants killed in a scratch copy. Not reviewed, not stamped, not
authorised, never run against the real tier. Brief:
`docs/preregistration/reviews/sonde_round4_rq41_counts_guard_review_request_20261215.md`.

**C4 — Zenodo remnants. MET, and re-verified independently rather than read from the incident log.**

The two flagged files are gone from the scratch copy, and the remaining tree matches the incident log exactly: two
READMEs, eight `results/` tables, and `code/tsfm_infer.py`. Four sha256 values are recorded in `deleted_shas.txt`
(the zip, `window_metrics.parquet`, `series.csv`, `site_table.csv`).

A fresh ID check was run over all **12** remaining files — every 8–15 digit run extracted, then tested with
`reserved.is_reserved`, per file rather than in aggregate:

| File | 8–15 digit candidates | reserved |
|---|---|---|
| `README.md` | 0 | 0 |
| `deleted_shas.txt` | 4 | 0 |
| `x/wq-tsfm-bench/README.md` | 0 | 0 |
| `x/wq-tsfm-bench/code/tsfm_infer.py` | 0 | 0 |
| `results/contamination.csv` | 1 | 0 |
| `results/csi_ci.json` | 0 | 0 |
| `results/dm_tests_tableA4.csv` | 0 | 0 |
| `results/friedman.json` | 1 | 0 |
| `results/robustness.csv` | 33 | 0 |
| `results/table_main.csv` | 33 | 0 |
| `results/warn_all.csv` | 2 | 0 |
| `results/warn_onset.csv` | 5 | 0 |
| **total** | **79** | **0** |

The 4 in `deleted_shas.txt` are digit runs inside the hex shas; the rest are numeric metric values. **0 of 79 are
reserved new-site IDs.** C4 holds on re-check.

The reviewer's caveat stands unchanged and is not discharged by this check: the checks are consistent with "no hourly
file was read" but cannot prove it, because the zip is gone. The assurance rests on the logged statement, and no
contradicting artefact exists.

---

## Conclusion

| Condition | State | Pin action needed now |
|---|---|---|
| C1 | **Met** by stamped revision 4; budget re-derived to 451/460 with 8.9 headroom | **None** |
| C2 | **Staged**, under independent review; pin v5 row `1b8e090db2fb` | None — awaiting review and the lead's stamp |
| C3 | **Met** in text; quote verified verbatim against METADATA | **None now.** TF3 HF revision sha is a forward obligation on E2 |
| C4 | **Met**, re-verified independently: 0 of 79 candidates reserved | **None** |

No re-pin of the amendment or of entry v5 is required on C1 or C3. Pin v5 remains current and additive.
