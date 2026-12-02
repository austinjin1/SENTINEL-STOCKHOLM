# SENTINEL-Biota (M5-X) — the lead's record of the test look scored 2026-11-13

Written by the campaign lead, 2026-11-13 17:01 EST (time from `date` in the same command). The look was claimed
2026-11-12T01:22:26 and scored **2026-11-13T16:16:51**. This is the first and so far only positive result of the
architecture-v2 campaign. Every number below was re-derived from the sealed files by the generator of this record,
which refuses to write if any check fails; none was copied from a workstream report. **The workstream has not read
these values** — it ran the claim, the chunks and the single seal and stopped, so the figures here are the lead's
and the lead is answerable for them.


## 1. What makes this a real test result

`dry_run` is **False** and `rehearsal` is **None** — had either been otherwise the numbers would not be test
numbers at all, which is the first thing that was checked and the cheapest way to fool oneself. The record sha256
matches the freeze (`ab4967e2af41d494d1b06929825987beea0485285bde8bb624c222b9ac092dc4`); the scoring-code closure
is pinned at `16f39015092a4dbf…`; `rescore_from_saved` is False and the list of earlier stopped results is
**empty**, so this is a first and only scoring, not a retry of one that was disliked. **All 11 sealed files re-
verify against `SHA256SUMS`** (`831aceb923d4977e…`), recomputed here rather than trusted. 569 registry rows were
written in one locked append.


Scored on **973 X-L** and **8121 X-U** held-out rows, over 9 and 19 folds, against **16 and 19 listed
comparators**.


## 2. The result: 6 of 12 targets labelled SOTA

The `SOTA` label here is not a point-estimate win. The generator of this record re-checked, for every row carrying
it, that **the paired bootstrap CI excludes zero, that all three seeds are positive, and that the row beats every
one of its listed comparators** — not merely the strongest. Any row failing any of those three would have stopped
this file being written.


| block | target | Δr² | 95% CI | Holm p | label |
|---|---|---|---|---|---|
| X-L | `log10_cond_us_cm` | +0.1067 | [+0.0573, +0.1670] | 0.0000 | SOTA (M5-X, X-L, within-region) |
| X-L | `log10_chloride_mg_l` | +0.0714 | [+0.0434, +0.1017] | 0.0000 | SOTA (M5-X, X-L, within-region) |
| X-L | `ph_lab` | +0.0525 | [+0.0271, +0.0793] | 0.0000 | SOTA (M5-X, X-L, within-region) |
| X-L | `log10_tn_mg_l` | +0.0304 | [+0.0130, +0.0483] | 0.0030 | SOTA (M5-X, X-L, within-region) |
| X-L | `log10_turbidity_ntu` | +0.0291 | [+0.0138, +0.0442] | 0.0000 | Above, not robust |
| X-L | `log10_tp_ug_l` | +0.0197 | [-0.0030, +0.0446] | 0.2916 | Inconclusive (underpowered) |
| X-U | `uk_log10_chloride_mg_l` | +0.0616 | [+0.0374, +0.0874] | 0.0000 | SOTA (M5-X, X-U, within-region) |
| X-U | `uk_log10_nitrate_mg_l` | +0.0260 | [+0.0138, +0.0388] | 0.0000 | Above, not robust |
| X-U | `uk_log10_nh4n_mg_l` | +0.0212 | [+0.0108, +0.0315] | 0.0000 | SOTA (M5-X, X-U, within-region) ⚠ |
| X-U | `uk_log10_cond25_us_cm` | +0.0137 | [-0.0005, +0.0287] | 0.2312 | Inconclusive (underpowered) |
| X-U | `uk_log10_orthop_mg_l` | +0.0086 | [-0.0018, +0.0187] | 0.2916 | Competitive |
| X-U | `uk_ph` | -0.0043 | [-0.0201, +0.0126] | 1.0000 | Inconclusive (underpowered) |

**6 SOTA, 2 above-but-not-robust, 1 competitive, 3 inconclusive** — and these counts were derived from the file,
with an assertion that the four groups partition all twelve rows, so none can be quietly dropped.


## 3. The caveats, which travel with every statement of this result

A positive result is where a campaign is most likely to deceive itself, so these are recorded with the same
prominence as the wins and are **not** optional context:


**(a) `uk_log10_nh4n_mg_l` carries a tolerance flag** — *realised MDE within tolerance of 0.02*. Its effect
(+0.0212) sits close to the smallest effect the study could reliably detect, so it is SOTA by the rule, on a
margin the design only just supports. It is reported as SOTA **with the flag attached**, never without.

**(b) Two targets beat the field but not everything in it.** `log10_turbidity_ntu` and `uk_log10_nitrate_mg_l`
have intervals excluding zero and three positive seeds, yet each loses to one listed comparator
(bens_rfg_gbm_tabpfn, tabpfn_community). They are **"above, not robust"** and must never be counted among the six.

**(c) One target is outright negative.** `uk_ph` at **-0.0043** [-0.0201, +0.0126], Holm p = 1.0000, beaten by
**4** listed comparators. On that target our model is worse than the alternatives, and that sentence travels with
the result.

**(d) One X-L test row was not scored**: 973 of 974 rows in the split were loaded. The gap is one row and it is
recorded rather than rounded away; X-U loaded all 8121.

**(e) Two comparators were not compared, each with its pre-declared reason**: `gjam` — not compared, with reason:
failed the pre-declared fidelity check (protocol v4.8 item 8 as corrected in v6); `trpi` — not compared, with
reason: TRPI is not in the EA dataset and its published taxon scores were not obtained under licence before the
freeze (protocol §6 item 5; v9 item 6). Both reasons were fixed before the look. An uncompared comparator is a gap
in the claim, not a silence in our favour, and is listed wherever the comparator set is listed.


## 4. What this result does and does not license

It licenses the statement that **on six of twelve targets, SENTINEL-Biota beats every listed comparator on held-
out test data, with intervals excluding zero and agreement across all three seeds** — one of them on a margin the
design only just supports. It licenses nothing about the other six targets, nothing about blocks or targets not in
this look, and nothing about any other SENTINEL model.


**The look is spent.** It was single-shot by design and is now scored; there is no second look at these rows under
any circumstance, and no rescore. Should anything later appear to warrant one, the answer is that the result
stands as scored — the protection the single-look rule provides exists precisely for the moment when someone wants
a different answer.


## 5. Why this record exists in this form

Three architecture rounds closed negative on the same day this one closed positive — SENTINEL-Lite earned no
label, SENTINEL-Microbe's D1 gate failed on 0 of 8 targets, and SENTINEL-Hydro's D2 arm stopped on a rule written
thirteen seconds before its first fit. A campaign that reports its negatives in that much detail and its single
positive in less would be telling the reader something false about its own care. The asymmetry is the thing to
guard against, so this record gives the caveats of the positive result more space than its wins.

