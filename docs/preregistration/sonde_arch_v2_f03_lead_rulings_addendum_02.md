# SENTINEL-Sonde (M1) — addendum 02 to the F-03 lead rulings: ruling F-5

Written by the campaign lead, 2026-11-12 07:54 EST (time from `date` in the same command). A second **addendum**
to `docs/preregistration/sonde_arch_v2_f03_lead_rulings.md` (sha256
`e240cf726c239ac7845775ae855a948475f9a83399ec0fd3469e721e846c4ce2`, 0444), which is not edited, and to addendum 01
(`efd519a861af65d1800ed3d630f6001f9380efd50271423eff4959edacd41731`, 0444), which is not edited either. Append-
only applies to the lead.


## F-5 — the first review's central conclusion was wrong for the hourly channels

**What the first review concluded.** That the leakage path F-03 names was "closed on every one of the four named
paths" — the GBM tables, the network batch, the Chronos row input and the two pooled floors. On the strength of
that the lead's rulings F-1 to F-3 treated the network-batch path as settled and dealt only with a residual cross-
site constant.


**What is now established.** It was not closed for the hourly channels of the network-batch path. `xh` is shaped
`(B, H_HOURS, C)` (`sentinel/models/sonde_v2/data_v2.py:295`), and the reviewed code blanked it with `xh[~ok[:,
k], j] = 0.0` — which zeroes **hour `j` of every channel** instead of **channel `j` across every hour**. So the
unusable climatology-derived hourly values the blanking exists to remove were left in the input, while zeros were
written into unrelated channels that should not have been touched.


**How it was found, which is the part worth recording.** Not by review of the blanking code, which two independent
readings had already passed. It was found by the workstream **while writing one of the three tests that ruling F-2
ordered** — the hourly test that could not previously exist because every test path ran with `hourly=False`. F-2
refused to defer those tests to a later dated deviation. Had they been deferred, this defect would have entered
the first fit.


**Independent confirmation.** The second review (`review.md` sha256
`2eb9763c373ae26e691ab4c62f907acca9d123098b5ff6d2168b11ee24582359`, `review.json`
`7800c27f942a4c2937f76d63c13fa4998328488d87c87f50bd92b13a395d6f12`, verdict `pass_with_lead_rulings`) established
it afresh rather than accepting the workstream's account. On a `(3, 336, 12)` array the old indexing zeroed hours
1 and 6 of all twelve channels — 24 entries, spurious zeros in other variables' channels and in the hour-of-day
sin/cos — while the blanked variable's own level channel kept 334 of 336 hours and its observed flag stayed 1 on
334 of 336. The corrected `xh[~ok[:, k], :, j]` zeroes channels 1 and 6 across all 336 hours and leaves every
other channel bit-identical. The reviewer's mutant `H_old_index` fails the new test, and the package's **old**
guards let that same mutant survive, which is the proof that the guard gap and the defect were the same gap.


## Scope, stated exactly and no more widely

Affected arms, by reading rather than by assumption: `TrainConfig.hourly` is True by default (`train_v2.py:31`),
C2 overrides it to False (`declared.py:36`) and R-NH is gated off (`sonde_v2_cv.py:192`); the GBM and Chronos
paths never read the hourly cube. So the defect would have reached **SONDE-HF C1, C3 and C4 on hourly-tier
sites**, and no other arm.

**No result is affected, and nothing is retracted.** M1 has fitted nothing: this generator asserted 0 fit rows
under `sonde/v2_step1` and `sonde/v2_cv`. The disclosure counts are also untouched: `n_blanked`, `n_rows_blanked`
and the §4.4 figures are computed from `ok`, not from `xh`, so no reported count was ever wrong.

**A limit of the evidence, recorded rather than glossed.** Neither review could size the affected hourly
population on the real CV site set, because that needs protected data. The hourly test runs synthetic parquet
through the real loader. So the statement is about which arms the defect reaches, not about how many rows it would
have touched.


## Ruling

(a) The first review's "all four paths closed" conclusion is **corrected** by this file. Any citation of that
review's conclusion carries this correction with it.

(b) **No write-up may state that the hourly channels are blanked, or that the F-03 leakage path is closed, without
naming F03-1 and F-5 and their fixes.** This is the same rule F-1(f) imposed for the static statistics, extended
to the hourly channels, and it is now the stronger of the two obligations because this defect was in the behaviour
and not only in the record.

(c) F-2 is vindicated and the general rule stands: a test ordered because a guard is missing is not deferrable to
a later entry, because the missing guard and a live defect are frequently the same thing. The lead will cite F-5
the next time a workstream proposes deferring a guard.

(d) The fix is already in and independently verified; no further code change is ordered by this file.


## Two inaccuracies in the follow-up, recorded rather than rewritten

The second review noted that the 0444 follow-up
(`docs/preregistration/sonde_arch_v2_deviations_v2_followup_01.md`, sha256
`e3e1bb5c4dcb50e83e3348a2db1cdd1e1faea6ad2fddaa98cd6b41a298a1a35a`) cites `lstm.py:146/148/161` where the pinned
file's lines are 143/148/159, and gives the diff as "+77 −8" where `numstat` reports +69 −8. Both are wrong and
neither is material: the extension point and the fix are as described, and the second review verified them by
execution. They are recorded here instead of being corrected in place, because the follow-up is 0444 and the lead
does not rewrite a pinned file to tidy it. A reader following those line numbers should use 143/148/159.


## What this file releases

Nothing by itself. It is a record action, and it is written **before** the stamp row so that the stamp cannot be
read as blessing the conclusion F-5 corrects.

